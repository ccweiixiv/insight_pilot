"""Bounded, dataframe-only tools. Plans reference immutable intermediate tables.

No expressions, Python, SQL, file paths or network operations are accepted from a model.
Structural validation is performed without computing the user's analysis.
"""

import json
import uuid
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.express as px
from pydantic import BaseModel, ConfigDict, Field

from backend.analysis import _date_bucket, _filter
from backend.config import DATA_DIR
from backend.models import (
    AnalysisIntent,
    ChartResult,
    ChartSpec,
    ExecutionRecord,
    FilterSpec,
    ToolWorkflow,
)
from backend.storage import records

MAX_ROWS = 1_000_000
MAX_CELLS = 4_000_000


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FilterParams(Params):
    filters: list[FilterSpec] = Field(min_length=1)


class SelectParams(Params):
    columns: list[str] = Field(min_length=1)


class CountParams(Params):
    by: list[str]
    output: str


class Metric(Params):
    column: str
    operation: Literal["sum", "mean", "median", "min", "max", "count", "nunique"]
    output: str


class AggregateParams(Params):
    by: list[str]
    metrics: list[Metric] = Field(min_length=1, max_length=30)


class MeltParams(Params):
    id_vars: list[str]
    value_vars: list[str] = Field(min_length=1, max_length=30)
    variable: str = "indicator"
    value: str = "value"


class JoinParams(Params):
    on: list[str] = Field(min_length=1)
    how: Literal["left", "inner"] = "left"
    cardinality: Literal["one_to_one", "many_to_one"] = "many_to_one"


class BroadcastParams(Params):
    """Attach a single totals row, never allow arbitrary cross joins."""


class ShiftParams(Params):
    column: str
    by: list[str]
    order_by: str
    periods: int = Field(default=1, ge=1, le=12)
    output: str


class ArithmeticParams(Params):
    left: str
    right: str
    operation: Literal["add", "subtract", "multiply", "divide"]
    output: str
    scale: float = Field(default=1, allow_inf_nan=False)


class FillParams(Params):
    columns: list[str] = Field(min_length=1)
    value: float = Field(default=0, allow_inf_nan=False)


class SortParams(Params):
    by: list[str] = Field(min_length=1)
    ascending: bool = True


class LimitParams(Params):
    count: int = Field(ge=1, le=5000)


class DateParams(Params):
    column: str
    grain: Literal["day", "week", "month", "quarter", "year"]
    output: str


class CorrelationParams(Params):
    columns: list[str] = Field(min_length=2, max_length=30)
    method: Literal["pearson"] = "pearson"


TOOLS = {
    "filter": (FilterParams, "依條件篩選資料列，條件以 AND 組合"),
    "select": (SelectParams, "選取欄位"),
    "group_count": (CountParams, "依 by 計算每組資料列筆數，含分組缺值"),
    "aggregate": (AggregateParams, "依 by 彙總多個命名指標；sum 忽略缺值，全空保留空值"),
    "melt": (MeltParams, "寬表轉長表；原始資料做 melt 會增加列數，分母宜先計算"),
    "join": (JoinParams, "按鍵合併兩個輸入；拒絕 many-to-many 與同名非鍵欄位"),
    "arithmetic": (ArithmeticParams, "兩數值欄逐列四則運算再乘 scale；除零回傳空值"),
    "fill_null": (FillParams, "明確補數值空值；不得把未知觀測擅自當成正常或零事件"),
    "sort": (SortParams, "排序資料列"),
    "limit": (LimitParams, "只保留前 count 列；僅用於使用者要求的排名或抽樣"),
    "date_bucket": (DateParams, "將日期轉成指定期間起始日期"),
    "correlation": (CorrelationParams, "Pearson 成對有效觀測；輸出 variable_x/variable_y/correlation"),
    "shift": (ShiftParams, "依 order_by 排序後，取每組前 periods 筆值；是相鄰觀測，不保證相鄰日曆期間"),
    "broadcast": (BroadcastParams, "第二輸入必須恰好一列，將全體彙總值附加到第一輸入每列"),
}


def catalog() -> dict[str, Any]:
    return {name: {"description": description, "parameters": schema.model_json_schema(),
                   "input_tables": 2 if name in ("join", "broadcast") else 1}
            for name, (schema, description) in TOOLS.items()}


def rate_workflow_example(intent: AnalysisIntent, frame: pd.DataFrame) -> ToolWorkflow | None:
    """Offer a checked composition example, never silently replace a model's plan.

    Only unambiguous binary = 1 rates with a shared population qualify. Missing
    values, differing denominators or other semantics must be planned explicitly.
    """
    requirements = intent.requirements
    first = requirements[0]
    groups = first.dimensions
    if not groups or not set(groups).issubset(frame.columns):
        return None
    flags = []
    requested = set()
    common_filters = sorted((f.column, f.op, f.value) for f in first.filters)
    for req in requirements:
        if (req.transform != "rate" or req.dimensions != groups or req.date_grain or req.top_n
                or sorted((f.column, f.op, f.value) for f in req.filters) != common_filters):
            return None
        if req.requested_presentation:
            requested.add(req.requested_presentation)
        if req.rate_filter:
            if req.rate_filter.op != "eq" or req.rate_filter.value not in ("1", "1.0"):
                return None
            flags.append(req.rate_filter.column)
        elif req.kind == "indicator_distribution" and req.measures:
            flags.extend(req.measures)
        else:
            return None
    flags = list(dict.fromkeys(flags))
    if requested - {"bar", "pivot"} or len(requested) > 1 or len(flags) > 30:
        return None
    if set(flags) & set(groups) or not set(flags).issubset(frame.columns):
        return None
    if any(not pd.api.types.is_numeric_dtype(frame[col]) or frame[col].isna().any()
           or not frame[col].isin([0, 1]).all() for col in flags):
        return None
    if frame[groups].isna().any().any() or len(groups) != 1:
        return None
    names = set(frame.columns)

    def fresh(base):
        while base in names:
            base += "_"
        names.add(base)
        return base

    total, indicator, events, rate = [fresh(name) for name in ("total_rows", "indicator", "event_count", "rate_percent")]
    steps = []
    source = "source"
    if first.filters:
        source = "population"
        steps.append({"id": source, "tool": "filter", "inputs": ["source"],
                      "parameters": {"filters": [f.model_dump() for f in first.filters]},
                      "purpose": "先套用所有指標共同母體條件"})
    steps.extend([
        {"id": "totals", "tool": "group_count", "inputs": [source],
         "parameters": {"by": groups, "output": total}, "purpose": "計算每組原始筆數作為共用分母"},
        {"id": "events", "tool": "aggregate", "inputs": [source],
         "parameters": {"by": groups, "metrics": [{"column": f, "operation": "sum", "output": f} for f in flags]},
         "purpose": "一次彙總每組所有 0/1 指標的事件數"},
        {"id": "long_events", "tool": "melt", "inputs": ["events"],
         "parameters": {"id_vars": groups, "value_vars": flags, "variable": indicator, "value": events},
         "purpose": "將各指標欄轉為事件類型與事件數兩欄"},
        {"id": "with_totals", "tool": "join", "inputs": ["long_events", "totals"],
         "parameters": {"on": groups, "how": "left", "cardinality": "many_to_one"},
         "purpose": "按類別對齊分子與共用分母，避免重複計數"},
        {"id": "rates", "tool": "arithmetic", "inputs": ["with_totals"],
         "parameters": {"left": events, "right": total, "operation": "divide", "output": rate, "scale": 100},
         "purpose": "以各事件數除以組內總筆數乘 100"},
    ])
    result = ToolWorkflow.model_validate({"steps": steps, "outputs": [
        {"source": "rates", "requirement_ids": [r.id for r in requirements], "title": intent.goal,
         "chart_type": next(iter(requested), "bar"), "x": groups[0], "y": rate,
         "series": indicator, "percent": True}],
        "explanation": "每組每個指標=1 的筆數 ÷ 同組原始母體筆數 × 100；指標無缺值且皆為 0/1。"
                       "同列可有多個事件，比例不必加總為 100%。"})
    validate_workflow(result, list(frame.columns), intent)
    return result


def _require(columns: set[str], names: list[str]) -> None:
    if len(names) != len(set(names)):
        raise ValueError("欄位不可重複")
    missing = set(names) - columns
    if missing:
        raise ValueError(f"不存在的欄位：{', '.join(sorted(missing))}；可用欄位：{', '.join(sorted(columns))}")


def _new(columns: set[str], names: list[str]) -> None:
    if any(not name.strip() for name in names) or len(names) != len(set(names)) or columns.intersection(names):
        raise ValueError("輸出欄位不可空白、重複或覆寫既有欄位")


class WorkflowValidationError(ValueError):
    def __init__(self, message: str, diagnostics: dict):
        self.diagnostics = diagnostics
        location = diagnostics.get("location", "workflow")
        super().__init__(f"{location}：{message}")


def validate_workflow(workflow: ToolWorkflow, source_columns: list[str], intent: AnalysisIntent) -> dict:
    diagnostics: dict[str, Any] = {"location": "workflow", "tables": {"source": sorted(source_columns)}}
    try:
        _validate_workflow(workflow, source_columns, intent, diagnostics)
    except ValueError as exc:
        raise WorkflowValidationError(str(exc), diagnostics) from exc
    return diagnostics["tables"]


def _validate_workflow(workflow: ToolWorkflow, source_columns: list[str], intent: AnalysisIntent,
                       diagnostics: dict) -> None:
    tables = {"source": set(source_columns)}
    ancestors: dict[str, set[str]] = {"source": set()}
    for step in workflow.steps:
        diagnostics.update(location=f"步驟 {step.id} ({step.tool})", step=step.model_dump(),
                           input_columns={ref: sorted(tables.get(ref, set())) for ref in step.inputs})
        if step.id in tables:
            raise ValueError(f"步驟 ID 重複或使用保留名稱：{step.id}")
        if len(step.inputs) != (2 if step.tool in ("join", "broadcast") else 1):
            expected = 2 if step.tool in ("join", "broadcast") else 1
            raise ValueError(f"{step.tool} 的輸入數量不正確：需要 {expected} 張表，實際 {len(step.inputs)}；"
                             "arithmetic 的 left/right 是同一張輸入表的欄位，不是兩張表")
        if any(ref not in tables for ref in step.inputs):
            raise ValueError(f"{step.id} 引用了不存在、尚未執行或循環依賴的輸入")
        p = TOOLS[step.tool][0].model_validate(step.parameters)
        cols = tables[step.inputs[0]].copy()
        if isinstance(p, FilterParams):
            _require(cols, list(dict.fromkeys(f.column for f in p.filters)))
        elif isinstance(p, SelectParams):
            _require(cols, p.columns)
            cols = set(p.columns)
        elif isinstance(p, CountParams):
            _require(cols, p.by)
            _new(set(p.by), [p.output])
            cols = set(p.by + [p.output])
        elif isinstance(p, AggregateParams):
            _require(cols, p.by)
            _require(cols, list(dict.fromkeys(m.column for m in p.metrics)))
            _new(set(p.by), [m.output for m in p.metrics])
            cols = set(p.by + [m.output for m in p.metrics])
        elif isinstance(p, MeltParams):
            _require(cols, p.id_vars + p.value_vars)
            _new(cols, [p.variable, p.value])
            cols = set(p.id_vars + [p.variable, p.value])
        elif isinstance(p, JoinParams):
            other = tables[step.inputs[1]]
            _require(cols, p.on)
            _require(other, p.on)
            if (cols & other) - set(p.on):
                conflict = sorted((cols & other) - set(p.on))
                raise ValueError(f"合併輸入含同名非鍵欄位：{', '.join(conflict)}；"
                                 "請用 select 移除不需要的重複欄位，或為各 aggregate/group_count 輸出設定不同名稱。"
                                 "不可把指標改成 join 鍵來避開衝突")
            cols |= other
        elif isinstance(p, ArithmeticParams):
            _require(cols, list(dict.fromkeys([p.left, p.right])))
            _new(cols, [p.output])
            cols.add(p.output)
        elif isinstance(p, BroadcastParams):
            other = tables[step.inputs[1]]
            _new(cols, list(other))
            cols |= other
        elif isinstance(p, ShiftParams):
            _require(cols, list(dict.fromkeys([p.column, p.order_by, *p.by])))
            _new(cols, [p.output])
            cols.add(p.output)
        elif isinstance(p, FillParams):
            _require(cols, p.columns)
        elif isinstance(p, SortParams):
            _require(cols, p.by)
        elif isinstance(p, DateParams):
            _require(cols, [p.column])
            _new(cols, [p.output])
            cols.add(p.output)
        elif isinstance(p, CorrelationParams):
            _require(cols, p.columns)
            cols = {"variable_x", "variable_y", "correlation"}
        tables[step.id] = cols
        diagnostics["tables"][step.id] = sorted(cols)
        ancestors[step.id] = {step.id}.union(*(ancestors[i] for i in step.inputs))
    covered: list[str] = []
    used: set[str] = set()
    for index, chart in enumerate(workflow.outputs):
        diagnostics.update(location=f"outputs[{index}] ({chart.title})", step=None,
                           output=chart.model_dump(), input_columns={chart.source: sorted(tables.get(chart.source, set()))})
        if chart.source not in tables or chart.source == "source":
            raise ValueError("圖表必須引用已定義的計算結果")
        try:
            _require(tables[chart.source], list(dict.fromkeys(
                [chart.x] + ([chart.y] if chart.y else []) + ([chart.series] if chart.series else []))))
        except ValueError as exc:
            raise ValueError(f"{exc}。若多個指標目前各佔一欄，先加 melt 步驟，"
                             "value_vars 列出指標欄，variable 產生 series，value 產生 y；"
                             "輸出 source 必須引用該 melt 結果。圖表不會自動建立 indicator 欄位") from exc
        if chart.chart_type != "histogram" and not chart.y:
            raise ValueError("圖表需要指定數值 Y 欄位")
        if chart.chart_type == "pivot" and not chart.series:
            raise ValueError("交叉表需要 series 欄位")
        if chart.chart_type == "pie" and chart.series:
            raise ValueError("圓餅圖不支援 series")
        covered.extend(chart.requirement_ids)
        used |= ancestors[chart.source]
    expected = {req.id for req in intent.requirements}
    if not set(covered).issubset(expected) or (intent.selection_mode == "all" and set(covered) != expected):
        raise ValueError("輸出未完整涵蓋需求，或引用了不存在的需求")
    if used != {step.id for step in workflow.steps}:
        raise ValueError("計畫包含不影響任何輸出的多餘步驟")


def chart_specs(workflow: ToolWorkflow) -> list[ChartSpec]:
    return [ChartSpec(title=c.title, chart_type=c.chart_type, x=c.x, y=c.y, series=c.series,
                      rationale=f"使用步驟 {c.source} 的結果；" + workflow.explanation)
            for c in workflow.outputs]


def _bounded(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) > MAX_ROWS or frame.size > MAX_CELLS:
        raise ValueError("中間結果超過資源限制（100 萬列／400 萬儲存格）")
    return frame


def apply_tool(tool: str, inputs: list[pd.DataFrame], parameters: dict) -> tuple[pd.DataFrame, list[str]]:
    p = TOOLS[tool][0].model_validate(parameters)
    df = inputs[0]
    notes: list[str] = []
    if isinstance(p, FilterParams):
        out = df
        for condition in p.filters:
            out = _filter(out, condition)
    elif isinstance(p, SelectParams):
        out = df[p.columns]
    elif isinstance(p, CountParams):
        out = (df.groupby(p.by, dropna=False, observed=True).size().reset_index(name=p.output)
               if p.by else pd.DataFrame({p.output: [len(df)]}))
    elif isinstance(p, AggregateParams):
        grouped = df.groupby(p.by, dropna=False, observed=True) if p.by else df
        columns = []
        for metric in p.metrics:
            values = grouped[metric.column]
            if metric.operation not in ("count", "nunique") and not pd.api.types.is_numeric_dtype(df[metric.column]):
                raise ValueError(f"{metric.column} 必須是數值欄位")
            result = values.sum(min_count=1) if metric.operation == "sum" else values.agg(metric.operation)
            if not p.by:
                result = pd.Series([result])
            columns.append(result.rename(metric.output))
            missing = int(df[metric.column].isna().sum())
            if missing:
                notes.append(f"{metric.column} 有 {missing} 個缺值；{metric.operation} 使用有效觀測")
        out = pd.concat(columns, axis=1).reset_index(drop=not bool(p.by))
    elif isinstance(p, MeltParams):
        rows = len(df) * len(p.value_vars)
        if rows > MAX_ROWS or rows * (len(p.id_vars) + 2) > MAX_CELLS:
            raise ValueError("寬轉長超過中間結果資源限制")
        out = df.melt(id_vars=p.id_vars, value_vars=p.value_vars, var_name=p.variable, value_name=p.value)
    elif isinstance(p, JoinParams):
        # many-to-one validation prevents multiplicative expansion before allocating output.
        if inputs[1].duplicated(p.on).any() or (p.cardinality == "one_to_one" and df.duplicated(p.on).any()):
            raise ValueError("合併鍵不符合唯一性要求；拒絕造成重複計數的合併")
        if len(df) * (len(df.columns) + len(inputs[1].columns) - len(p.on)) > MAX_CELLS:
            raise ValueError("合併超過中間結果資源限制")
        out = df.merge(inputs[1], on=p.on, how=p.how, validate=p.cardinality)
    elif isinstance(p, BroadcastParams):
        if len(inputs[1]) != 1:
            raise ValueError("broadcast 的第二輸入必須恰好一列")
        if len(df) * (len(df.columns) + len(inputs[1].columns)) > MAX_CELLS:
            raise ValueError("broadcast 超過中間結果資源限制")
        out = df.assign(**inputs[1].iloc[0].to_dict())
    elif isinstance(p, ShiftParams):
        if df.duplicated([*p.by, p.order_by]).any():
            raise ValueError("同組排序鍵重複，無法確定前一期；請先彙總")
        out = df.sort_values([*p.by, p.order_by]).copy()
        grouped = out.groupby(p.by, dropna=False, observed=True) if p.by else out
        out[p.output] = grouped[p.column].shift(p.periods)
        notes.append(f"前 {p.periods} 筆依 {p.order_by} 排序的觀測；缺少期間不會自動補齊")
    elif isinstance(p, ArithmeticParams):
        if any(not pd.api.types.is_numeric_dtype(df[col]) for col in (p.left, p.right)):
            raise ValueError("四則運算只接受數值欄位")
        left, right = df[p.left], df[p.right]
        if p.operation == "divide":
            zeros = int(right.eq(0).sum())
            if zeros:
                notes.append(f"分母為零的 {zeros} 列保留空值，不視為 0%")
            result = left / right.replace(0, np.nan)
        elif p.operation == "multiply":
            result = left * right
        elif p.operation == "subtract":
            result = left - right
        else:
            result = left + right
        out = df.assign(**{p.output: (result * p.scale).replace([np.inf, -np.inf], np.nan)})
    elif isinstance(p, FillParams):
        if any(not pd.api.types.is_numeric_dtype(df[col]) for col in p.columns):
            raise ValueError("補值工具只接受數值欄位")
        notes.append(f"明確將 {', '.join(p.columns)} 的缺值補為 {p.value}")
        out = df.fillna(dict.fromkeys(p.columns, p.value))
    elif isinstance(p, SortParams):
        out = df.sort_values(p.by, ascending=p.ascending)
    elif isinstance(p, LimitParams):
        out = df.head(p.count)
        if len(out) < len(df):
            notes.append(f"依計畫只保留前 {p.count} 列（原為 {len(df)} 列）")
    elif isinstance(p, DateParams):
        out = df.assign(**{p.output: _date_bucket(df[p.column], p.grain)})
        if out[p.output].isna().any():
            notes.append("無效或缺少日期保留為空值分組")
    elif isinstance(p, CorrelationParams):
        if any(not pd.api.types.is_numeric_dtype(df[col]) for col in p.columns):
            raise ValueError("相關分析只接受數值欄位")
        matrix = df[p.columns].corr(method=p.method)
        out = matrix.rename_axis("variable_x").reset_index().melt(
            id_vars="variable_x", var_name="variable_y", value_name="correlation")
        notes.append("Pearson 使用成對有效觀測；常數或共同觀測不足的配對保留空值；相關不代表因果")
    else:
        raise TypeError("未知工具")
    return _bounded(out.copy()), notes


def table_summary(frame: pd.DataFrame, aggregated: bool) -> dict:
    summary: dict[str, Any] = {"rows": len(frame), "columns": [
        {"name": str(col), "dtype": str(frame[col].dtype), "missing": int(frame[col].isna().sum())}
        for col in frame.columns]}
    # Raw observations never enter intermediate review prompts.
    if aggregated:
        summary["sample"] = records(frame, 8)
    return summary


def execute_workflow(frame: pd.DataFrame, workflow: ToolWorkflow, review, progress=None, *, final_review=None):
    tables = {"source": _bounded(frame)}
    aggregated = {"source": False}
    report: list[ExecutionRecord] = []
    notes: list[str] = []

    def publish():
        if progress:
            progress([item.model_dump(mode="json") for item in report])

    for step in workflow.steps:
        entry = ExecutionRecord(step_id=step.id, tool=step.tool, status="running")
        report.append(entry)
        publish()
        try:
            result, warnings = apply_tool(step.tool, [tables[i] for i in step.inputs], step.parameters)
            if sum(table.size for table in tables.values()) + result.size > 12_000_000:
                raise ValueError("計畫保留的中間結果超過 1,200 萬儲存格，請簡化計畫")
            aggregated[step.id] = (step.tool in ("aggregate", "group_count", "correlation")
                                   or all(aggregated[i] for i in step.inputs))
            entry.summary = table_summary(result, aggregated[step.id])
            entry.summary["inputs"] = {
                ref: table_summary(tables[ref], aggregated[ref]) for ref in step.inputs}
            entry.summary["limitations"] = warnings
            entry.status = "reviewing"
            publish()
            entry.review = review(step, entry.summary, [item.model_dump(mode="json") for item in report[:-1]])
            if not entry.review.approved:
                raise ValueError(f"Agent 未確認步驟 {step.id}：{entry.review.reason}。請修改需求並重新確認計畫")
            tables[step.id] = result
            notes.extend(warnings)
            entry.status = "completed"
            publish()
        except Exception as exc:
            entry.status = "failed"
            entry.error = str(exc)
            publish()
            raise
    # Global completeness is checked only after all intermediate calculations exist.
    if final_review is not None:
        outputs = [{"output": output.model_dump(),
                    "result": table_summary(tables[output.source], aggregated[output.source])}
                   for output in workflow.outputs]
        previous = [item.model_dump(mode="json") for item in report]
        entry = ExecutionRecord(step_id="__final_review__", tool="final_review", status="reviewing",
                                summary={"outputs": outputs})
        report.append(entry)
        publish()
        try:
            entry.review = final_review(outputs, previous)
            if not entry.review.approved:
                raise ValueError(f"Agent 未確認最終輸出：{entry.review.reason}。請修改需求並重新確認計畫")
            entry.status = "completed"
            publish()
        except Exception as exc:
            entry.status = "failed"
            entry.error = str(exc)
            publish()
            raise
    # No charts/exports are produced until intermediate and final reviews pass.
    charts = []
    for output in workflow.outputs:
        data = tables[output.source]
        if data.empty:
            raise ValueError(f"{output.title} 沒有可呈現的資料")
        if len(data) > 5000:
            raise ValueError("圖表結果超過 5,000 列；請先彙總或明確要求抽樣")
        if output.y and not pd.api.types.is_numeric_dtype(data[output.y]):
            raise ValueError("圖表 Y 欄位必須是數值")
        if output.chart_type == "pivot":
            matrix = data.pivot(index=output.x, columns=output.series, values=output.y)
            fig = px.imshow(matrix, text_auto=True, title=output.title)
        elif output.chart_type == "pie":
            fig = px.pie(data, names=output.x, values=output.y, title=output.title)
        else:
            renderer = getattr(px, output.chart_type)
            kwargs = {"x": output.x, "y": output.y, "color": output.series, "title": output.title}
            if output.chart_type == "bar":
                kwargs["barmode"] = "group"
            fig = renderer(data, **kwargs)
        fig.update_layout(template="plotly_white")
        if output.percent and output.chart_type not in ("pivot", "pie"):
            fig.update_yaxes(ticksuffix="%")
        identifier = uuid.uuid4().hex
        data.to_csv(DATA_DIR / f"chart-{identifier}.csv", index=False, encoding="utf-8-sig")
        charts.append(ChartResult(id=identifier, title=output.title, figure=json.loads(fig.to_json()),
                                  table=records(data, 200), summary={"rows": len(data), "source_rows": len(frame),
                                  "workflow_source": output.source, "percent": output.percent}))
    return charts, list(dict.fromkeys(notes)), report
