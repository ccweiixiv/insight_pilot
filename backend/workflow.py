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
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
from backend.tracing import span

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
    on: list[str] | None = Field(default=None, min_length=1)
    left_on: list[str] | None = Field(default=None, min_length=1)
    right_on: list[str] | None = Field(default=None, min_length=1)
    how: Literal["left", "inner"] = "left"
    cardinality: Literal["one_to_one", "many_to_one"] = "many_to_one"

    @model_validator(mode="after")
    def keys(self):
        if self.on:
            if self.left_on or self.right_on:
                raise ValueError("on 與 left_on/right_on 不可混用")
        elif not self.left_on or not self.right_on or len(self.left_on) != len(self.right_on):
            raise ValueError("請提供 on 或等長的 left_on/right_on")
        for keys in (self.on, self.left_on, self.right_on):
            if keys and len(set(keys)) != len(keys):
                raise ValueError("合併鍵不可重複")
        return self

    def key_pair(self):
        return (self.on, self.on) if self.on else (self.left_on, self.right_on)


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


class DropNullParams(Params):
    columns: list[str] = Field(min_length=1)


class RenameParams(Params):
    columns: dict[str, str] = Field(min_length=1)


class CheckDataParams(Params):
    numeric: list[str] = Field(default_factory=list)
    binary: list[str] = Field(default_factory=list)
    no_null: list[str] = Field(default_factory=list)


class BucketParams(Params):
    column: str
    output: str
    method: Literal["fixed", "quantile"] = "quantile"
    bins: int = Field(default=4, ge=2, le=20)
    edges: list[float] = Field(default_factory=list, max_length=21)

    @model_validator(mode="after")
    def ordered_edges(self):
        if self.method == "fixed" and (len(self.edges) < 2 or any(
            not np.isfinite(x) for x in self.edges) or any(a >= b for a, b in zip(self.edges, self.edges[1:]))):
            raise ValueError("固定分箱需要至少兩個有限且遞增的邊界")
        return self


class DistributionParams(Params):
    by: list[str] = Field(default_factory=list)
    columns: list[str] = Field(min_length=1, max_length=30)
    panel_by: list[str] = Field(default_factory=list)
    units: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)


TOOLS = {
    "filter": (FilterParams, "依條件篩選資料列，條件以 AND 組合"),
    "select": (SelectParams, "選取欄位"),
    "group_count": (CountParams, "依 by 計算每組資料列筆數，含分組缺值"),
    "aggregate": (AggregateParams, "依 by 彙總多個命名指標；sum 忽略缺值，全空保留空值"),
    "melt": (MeltParams, "寬表轉長表；原始資料做 melt 會增加列數，分母宜先計算"),
    "join": (JoinParams, "只在兩表有實際關聯欄位時按 on 或 left_on/right_on 合併；不能用空鍵、null 鍵或無鍵合併；拒絕 many-to-many 與同名非鍵欄位。附加單列總計請用 broadcast"),
    "arithmetic": (ArithmeticParams, "兩數值欄逐列四則運算再乘 scale；除零回傳空值"),
    "fill_null": (FillParams, "明確補數值空值；不得把未知觀測擅自當成正常或零事件"),
    "sort": (SortParams, "排序資料列"),
    "limit": (LimitParams, "只保留前 count 列；僅用於使用者要求的排名或抽樣"),
    "date_bucket": (DateParams, "將日期轉成指定期間起始日期"),
    "correlation": (CorrelationParams, "Pearson 成對有效觀測；輸出 variable_x/variable_y/correlation"),
    "shift": (ShiftParams, "依 order_by 排序後，取每組前 periods 筆值；是相鄰觀測，不保證相鄰日曆期間"),
    "broadcast": (BroadcastParams, "第二輸入必須恰好一列，將全體彙總值附加到第一輸入每列；兩表欄名不能重複，產生總計時須使用不同的 output 名稱"),
    "numeric_bucket": (BucketParams, "數值依明確邊界或指定數量的分位數分箱；缺值不補零，實際邊界記錄於限制"),
    "distribution": (DistributionParams, "按 by 計算每數值欄的有效數、平均、標準差、最小值、四分位數、中位數與最大值；輸出 measure/panel/n/mean/std/min/q1/median/q3/max，保留分組缺值"),
    "drop_null": (DropNullParams, "明確排除指定欄位缺值列，回報排除列數；不改寫未知事件"),
    "rename": (RenameParams, "依明確欄名映射建立欄位別名，不改變觀測或欄位業務意義"),
    "check_data": (CheckDataParams, "在已套用母體與合併後核對數值型別、二元事件與禁止缺值條件；不改變資料列"),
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


def validate_workflow(workflow: ToolWorkflow, source_columns: list[str] | dict[str, list[str]], intent: AnalysisIntent) -> dict:
    sources = source_columns if isinstance(source_columns, dict) else {"source": source_columns}
    diagnostics: dict[str, Any] = {"location": "workflow", "tables": {k: sorted(v) for k, v in sources.items()}}
    try:
        _validate_workflow(workflow, source_columns, intent, diagnostics)
    except WorkflowValidationError:
        raise
    except ValueError as exc:
        raise WorkflowValidationError(str(exc), diagnostics) from exc
    return diagnostics["tables"]


def repair_wide_aggregate_outputs(workflow: ToolWorkflow) -> ToolWorkflow:
    """Make a chart of several named aggregate metrics reference an actual long table.

    This only changes presentation shape. It never changes filters, groups, metrics,
    or calculations; the full workflow still needs validation and semantic review.
    """
    plan = workflow.model_dump()
    steps = {step["id"]: step for step in plan["steps"]}
    used_ids = set(steps) | {"source"}
    repaired = False
    for chart in plan["outputs"]:
        parent = steps.get(chart["source"])
        if not parent or parent["tool"] != "aggregate":
            continue
        params = parent["parameters"]
        group = params.get("by", [])
        metrics = [metric.get("output") for metric in params.get("metrics", [])]
        if len(metrics) < 2 or not all(isinstance(name, str) and name for name in metrics):
            continue
        wide = set(group + metrics)
        missing_y = not chart.get("y") and chart["chart_type"] != "histogram"
        missing_series = bool(chart.get("series")) and chart["series"] not in wide
        pivot_series = chart["chart_type"] == "pivot" and not chart.get("series")
        if not (missing_y or missing_series or pivot_series) or len(plan["steps"]) >= 24:
            continue
        variable = chart.get("series") if missing_series else "metric"
        if not variable or variable in wide:
            variable = "metric"
        while variable in wide:
            variable += "_"
        value = "metric_value"
        while value in wide or value == variable:
            value += "_"
        step_id = "chart_metrics"
        suffix = 2
        while step_id in used_ids:
            step_id = f"chart_metrics_{suffix}"
            suffix += 1
        used_ids.add(step_id)
        plan["steps"].append({"id": step_id, "tool": "melt", "inputs": [parent["id"]],
                              "parameters": {"id_vars": group, "value_vars": metrics,
                                             "variable": variable, "value": value},
                              "purpose": "將多個彙總指標轉為圖表可引用的指標名稱與數值"})
        chart["source"] = step_id
        chart["y"] = value
        chart["series"] = variable
        if chart["x"] not in group and chart["x"] != variable:
            chart["x"] = variable
            chart["series"] = group[0] if group else None
        repaired = True
    if repaired:
        plan["explanation"] += " 圖表將多個彙總欄位轉為指標名稱與數值欄；原始計算條件未變。"
        return ToolWorkflow.model_validate(plan)
    return workflow


def _validate_workflow(workflow: ToolWorkflow, source_columns: list[str] | dict[str, list[str]], intent: AnalysisIntent,
                       diagnostics: dict) -> None:
    sources = source_columns if isinstance(source_columns, dict) else {"source": source_columns}
    tables = {k: set(v) for k, v in sources.items()}
    ancestors: dict[str, set[str]] = {k: set() for k in sources}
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
        try:
            p = TOOLS[step.tool][0].model_validate(step.parameters)
        except ValueError as exc:
            if step.tool == "join" and not any(
                step.parameters.get(name) for name in ("on", "left_on", "right_on")
            ):
                raise ValueError(
                    "join 缺少關聯欄位；若第二輸入是單列總計，請使用 broadcast 並給總計欄位不同名稱"
                ) from exc
            if isinstance(exc, ValidationError):
                reasons = "; ".join(
                    str(error["msg"]).removeprefix("Value error, ") for error in exc.errors()
                )
                raise WorkflowValidationError(f"{step.tool} 參數無效：{reasons}", diagnostics) from exc
            raise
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
            left_keys, right_keys = p.key_pair()
            _require(cols, left_keys)
            _require(other, right_keys)
            shared_keys = {left for left, right in zip(left_keys, right_keys) if left == right}
            if (cols & other) - shared_keys:
                conflict = sorted((cols & other) - shared_keys)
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
        elif isinstance(p, DropNullParams):
            _require(cols, p.columns)
        elif isinstance(p, RenameParams):
            _require(cols, list(p.columns))
            _new(cols - p.columns.keys(), list(p.columns.values()))
            cols = {p.columns.get(name, name) for name in cols}
        elif isinstance(p, CheckDataParams):
            _require(cols, list(dict.fromkeys(p.numeric + p.binary + p.no_null)))
        elif isinstance(p, BucketParams):
            _require(cols, [p.column])
            _new(cols, [p.output])
            cols.add(p.output)
        elif isinstance(p, DistributionParams):
            _require(cols, p.by + p.columns)
            _require(set(p.by), p.panel_by)
            outputs = ["measure", "panel", "n", "mean", "std", "min", "q1", "median", "q3", "max"]
            _new(set(p.by), outputs)
            cols = set(p.by + outputs)
        tables[step.id] = cols
        diagnostics["tables"][step.id] = sorted(cols)
        ancestors[step.id] = {step.id}.union(*(ancestors[i] for i in step.inputs))
    covered: list[str] = []
    used: set[str] = set()
    output_errors: list[tuple[str, str, dict]] = []
    for index, chart in enumerate(workflow.outputs):
        location = f"outputs[{index}] ({chart.title})"
        context = {"location": location, "step": None, "output": chart.model_dump(),
                   "input_columns": {chart.source: sorted(tables.get(chart.source, set()))}}
        diagnostics.update(context)
        error = None
        if chart.source not in tables or chart.source in sources:
            error = "圖表必須引用已定義的計算結果"
        else:
            try:
                _require(tables[chart.source], list(dict.fromkeys(
                    [chart.x] + ([chart.y] if chart.y else []) + ([chart.series] if chart.series else [])
                    + ([chart.facet] if chart.facet else []))))
            except ValueError as exc:
                error = (f"{exc}。若多個指標目前各佔一欄，先加 melt 步驟，"
                         "value_vars 列出指標欄，variable 產生 series，value 產生 y；"
                         "輸出 source 必須引用該 melt 結果。圖表不會自動建立 indicator 欄位")
        if error is None and chart.chart_type != "histogram" and not chart.y:
            error = "圖表需要指定數值 Y 欄位"
        if error is None and chart.chart_type == "pivot" and not chart.series:
            error = "交叉表需要 series 欄位"
        if error is None and chart.chart_type == "pie" and chart.series:
            error = "圓餅圖不支援 series"
        if error:
            output_errors.append((location, error, context))
            continue
        covered.extend(chart.requirement_ids)
        used |= ancestors[chart.source]
    if output_errors:
        _, message, first = output_errors[0]
        diagnostics.update(first)
        diagnostics["output_errors"] = [{"location": where, "message": detail}
                                        for where, detail, _ in output_errors]
        remainder = "; ".join(f"{where}：{detail}" for where, detail, _ in output_errors[1:])
        raise WorkflowValidationError(message + ("; " + remainder if remainder else ""), diagnostics)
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
    elif isinstance(p, DropNullParams):
        out = df.dropna(subset=p.columns)
        notes.append(f"依 {', '.join(p.columns)} 排除缺值 {len(df) - len(out)} 列")
    elif isinstance(p, RenameParams):
        out = df.rename(columns=p.columns)
    elif isinstance(p, CheckDataParams):
        if any(not pd.api.types.is_numeric_dtype(df[name]) for name in p.numeric):
            raise ValueError("分析契約要求的欄位必須是數值")
        for name in p.binary:
            if not df[name].dropna().isin([0, 1]).all():
                raise ValueError(f"{name} 不是0/1事件，需重新確認事件定義")
            missing = int(df[name].isna().sum())
            if missing:
                notes.append(f"{name} 有 {missing} 個未知事件狀態，排除於該事件比較與分母；未補成零")
        if any(df[name].isna().any() for name in p.no_null):
            raise ValueError("套用母體或合併後出現契約禁止的缺值，請重新規劃缺值政策")
        out = df
    elif isinstance(p, BucketParams):
        if not pd.api.types.is_numeric_dtype(df[p.column]):
            raise ValueError("分箱欄位必須是數值")
        if p.method == "quantile":
            buckets, edges = pd.qcut(df[p.column], p.bins, duplicates="drop", retbins=True)
            if len(edges) < 2:
                raise ValueError("欄位不同數值不足以建立分位數區間，請改用固定邊界")
        else:
            edges = p.edges
            buckets = pd.cut(df[p.column], edges, include_lowest=True)
        out = df.assign(**{p.output: buckets.astype("string")})
        notes.append(f"{p.column} 分箱邊界：{list(map(float, edges))}；區間外或缺值保留為空")
    elif isinstance(p, DistributionParams):
        if any(not pd.api.types.is_numeric_dtype(df[name]) for name in p.columns):
            raise ValueError("分布摘要只接受數值欄位")
        group_count = df[p.by].drop_duplicates().shape[0] if p.by else 1
        if group_count * len(p.columns) > 5000:
            raise ValueError("分布摘要超過 5,000 列，請減少分組")
        rows = []
        groups = df.groupby(p.by, dropna=False, observed=True) if p.by else [((), df)]
        for keys, group in groups:
            keys = keys if isinstance(keys, tuple) else (keys,)
            labels = dict(zip(p.by, keys))
            for column in p.columns:
                values = group[column].dropna()
                quantiles = values.quantile([.25, .5, .75])
                label = column + (f" [{p.units[column]}]" if p.units.get(column) else "")
                panel = " · ".join([label, *(f"{p.labels.get(key, key)}={labels[key]}" for key in p.panel_by)])
                rows.append({**labels, "measure": column, "panel": panel, "n": len(values),
                             "mean": values.mean(), "std": values.std(), "min": values.min(),
                             "q1": quantiles.loc[.25], "median": quantiles.loc[.5],
                             "q3": quantiles.loc[.75], "max": values.max()})
        out = pd.DataFrame(rows, columns=p.by + ["measure", "panel", "n", "mean", "std", "min", "q1", "median", "q3", "max"])
        notes.append("分布圖使用全量資料的四分位數摘要；鬚線顯示最小至最大值，不顯示逐筆離群點。各欄缺值以有效觀測計算。")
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
        left_keys, right_keys = p.key_pair()
        # SQL-style null keys never match. Validate cardinality only for joinable keys.
        right = inputs[1].dropna(subset=right_keys)
        valid_left = df.dropna(subset=left_keys)
        if right.duplicated(right_keys).any() or (p.cardinality == "one_to_one" and valid_left.duplicated(left_keys).any()):
            raise ValueError("合併鍵不符合唯一性要求；拒絕造成重複計數的合併")
        shared_keys = {left for left, right_key in zip(left_keys, right_keys) if left == right_key}
        if (set(df.columns) & set(right.columns)) - shared_keys:
            raise ValueError("合併輸入含同名非鍵欄位")
        if len(df) * (len(df.columns) + len(right.columns) - len(shared_keys)) > MAX_CELLS:
            raise ValueError("合併超過中間結果資源限制")
        # Match diagnostics do not materialize a potentially oversized merged table.
        left_index = pd.MultiIndex.from_frame(df[left_keys])
        right_index = pd.MultiIndex.from_frame(right[right_keys])
        matched = left_index.isin(right_index)
        right_matched = right_index.isin(pd.MultiIndex.from_frame(valid_left[left_keys]))
        notes.append(f"合併左表未匹配 {int((~matched).sum())} 列；右表未匹配 "
                     f"{int((~right_matched).sum()) + len(inputs[1]) - len(right)} 列；空關聯鍵不互相匹配")
        out = df.merge(right, left_on=left_keys, right_on=right_keys, how=p.how,
                       validate="many_to_one")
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


def distribution_figure(data, output):
    panels = list(data[output.facet].drop_duplicates()) if output.facet else [None]
    if len(panels) > 24:
        raise ValueError("分布圖超過 24 個面板，請縮小分組範圍")
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig = make_subplots(rows=rows, cols=columns, subplot_titles=[str(p or "") for p in panels])
    series = list(data[output.series].drop_duplicates()) if output.series else [None]
    for index, panel in enumerate(panels):
        subset = data[data[output.facet].eq(panel)] if output.facet else data
        for color, label in enumerate(series):
            selected = subset[subset[output.series].eq(label)] if output.series else subset
            fig.add_trace(go.Box(
                x=selected[output.x].astype(str).tolist(), q1=selected.q1.tolist(),
                median=selected["median"].tolist(), q3=selected.q3.tolist(),
                lowerfence=selected["min"].tolist(), upperfence=selected["max"].tolist(),
                name=str(label) if label is not None else "分布", legendgroup=str(label),
                offsetgroup=str(label), showlegend=index == 0 and output.series is not None,
                marker_color=px.colors.qualitative.Plotly[color % 10],
                customdata=selected[["n", "mean", "std"]].values.tolist(),
                hovertemplate="%{x}<br>中位數=%{median}<br>n=%{customdata[0]}<br>平均=%{customdata[1]}<extra>%{fullData.name}</extra>"),
                row=index // columns + 1, col=index % columns + 1)
    fig.update_layout(title=output.title, boxmode="group", height=max(400, rows * 300))
    return fig


def execute_workflow(frame: pd.DataFrame | dict[str, pd.DataFrame], workflow: ToolWorkflow, review, progress=None, *, final_review=None, source_labels: dict[str, str] | None = None):
    sources = frame if isinstance(frame, dict) else {"source": frame}
    tables = {name: _bounded(data) for name, data in sources.items()}
    if sum(data.size for data in tables.values()) > 12_000_000:
        raise ValueError("多來源合計超過 1,200 萬儲存格")
    source_rows = {name: len(data) for name, data in sources.items()}
    aggregated = {name: False for name in sources}
    lineage = {name: {name} for name in sources}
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
            with span("tool:" + step.tool, {"step_id": step.id, "inputs": step.inputs,
                                             "parameters": step.parameters}) as trace:
                result, warnings = apply_tool(step.tool, [tables[i] for i in step.inputs], step.parameters)
                trace.update(table_summary(result, step.tool in ("aggregate", "group_count", "correlation", "distribution")))
            if sum(table.size for table in tables.values()) + result.size > 12_000_000:
                raise ValueError("計畫保留的中間結果超過 1,200 萬儲存格，請簡化計畫")
            aggregated[step.id] = (step.tool in ("aggregate", "group_count", "correlation", "distribution")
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
            lineage[step.id] = set().union(*(lineage[ref] for ref in step.inputs))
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
        if output.chart_type == "box" and {"q1", "median", "q3", "n"}.issubset(data.columns):
            fig = distribution_figure(data, output)
        elif output.chart_type == "pivot":
            matrix = data.pivot(index=output.x, columns=output.series, values=output.y)
            fig = px.imshow(matrix, text_auto=True, title=output.title)
        elif output.chart_type == "pie":
            fig = px.pie(data, names=output.x, values=output.y, title=output.title)
        else:
            renderer = getattr(px, output.chart_type)
            kwargs = {"x": output.x, "y": output.y, "color": output.series, "title": output.title}
            if output.chart_type == "bar":
                kwargs["barmode"] = "group"
            if output.facet:
                kwargs.update(facet_col=output.facet, facet_col_wrap=3)
            fig = renderer(data, **kwargs)
            if output.independent_axes:
                fig.update_yaxes(matches=None)
        # Keep stable references in the plan/table; human-readable source names in the chart.
        def display_label(label):
            for source, name in (source_labels or {}).items():
                label = label.replace(f"{source}::", f"{name} · ")
            return label

        for axis in ("xaxis", "yaxis"):
            title = getattr(fig.layout, axis).title.text
            if title:
                getattr(fig.layout, axis).title.text = display_label(title)
        if fig.layout.legend.title.text:
            fig.layout.legend.title.text = display_label(fig.layout.legend.title.text)
        for trace in fig.data:
            if trace.hovertemplate:
                trace.hovertemplate = display_label(trace.hovertemplate)
        fig.update_layout(template="plotly_white")
        if output.percent and output.chart_type not in ("pivot", "pie"):
            fig.update_yaxes(ticksuffix="%")
        identifier = uuid.uuid4().hex
        data.to_csv(DATA_DIR / f"chart-{identifier}.csv", index=False, encoding="utf-8-sig")
        output_source_rows = {name: rows for name, rows in source_rows.items() if name in lineage[output.source]}
        charts.append(ChartResult(id=identifier, title=output.title, figure=json.loads(fig.to_json()),
                                  table=records(data, 200), summary={"rows": len(data), "source_rows": sum(output_source_rows.values()), "source_row_counts": output_source_rows,
                                  "workflow_source": output.source, "percent": output.percent}))
    return charts, list(dict.fromkeys(notes)), report
