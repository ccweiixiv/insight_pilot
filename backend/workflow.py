"""Bounded, dataframe-only tools. Plans reference immutable intermediate tables.

No expressions, Python, SQL, file paths or network operations are accepted from a model.
Structural validation is performed without computing the user's analysis.
"""

import json
import re
import uuid
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.analysis import _date_bucket, _filter, parse_dates
from backend.config import DATA_DIR
from backend.dates import misordered_text
from backend.jobs import check_deadline
from backend.models import (
    AnalysisIntent,
    ChartResult,
    ChartSpec,
    ExecutionRecord,
    FilterSpec,
    ToolStep,
    ToolWorkflow,
)
from backend.storage import records
from backend.tracing import span
from backend.units import describe, factor

MAX_ROWS = 1_000_000
MAX_CELLS = 4_000_000


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expr(Params):
    op: Literal["column", "literal", "add", "subtract", "multiply", "divide",
                "eq", "ne", "gt", "ge", "lt", "le", "and", "or", "not",
                "is_null", "contains", "starts_with", "concat", "coalesce", "case_when", "convert_unit"]
    column: str | None = None
    value: Any = None
    from_unit: str | None = Field(default=None, description="只用於 convert_unit：args 目前的單位，例如仟元")
    to_unit: str | None = Field(default=None, description="只用於 convert_unit：要換成的單位，例如億元")
    args: list["Expr"] = Field(
        default_factory=list,
        max_length=20,
        description=(
            "運算元；case_when 必須依序為 condition, value，可重複多組，"
            "最後只放一個 else，因此總數必須是大於等於 3 的奇數"
        ),
    )

    @model_validator(mode="after")
    def shape(self):
        if self.op == "column" and (not self.column or self.args):
            raise ValueError("column expression 需要 column 且不可有 args")
        if self.op == "literal" and self.args:
            raise ValueError("literal expression 不可有 args")
        arity = {"not": 1, "is_null": 1, "convert_unit": 1, "contains": 2, "starts_with": 2}
        if self.op in arity and len(self.args) != arity[self.op]:
            raise ValueError(f"{self.op} 需要 {arity[self.op]} 個 args")
        if self.op in {"and", "or"} and len(self.args) < 2:
            raise ValueError(f"{self.op} 至少需要兩個 args")
        if self.op == "concat" and len(self.args) < 2:
            raise ValueError("concat 至少需要兩個 args")
        if self.op == "case_when" and (len(self.args) < 3 or len(self.args) % 2 == 0):
            raise ValueError("case_when 需要 condition/value 配對及最後一個 else（奇數個 args）")
        if self.op == "coalesce" and not self.args:
            raise ValueError("coalesce 至少需要一個 arg")
        if self.op not in {"column", "literal", "coalesce", "case_when", "and", "or", "concat", *arity} and len(self.args) != 2:
            raise ValueError(f"{self.op} 需要兩個 args")
        if self.op == "convert_unit":
            if not self.from_unit or not self.to_unit:
                raise ValueError("convert_unit 需要 from_unit 與 to_unit")
            factor(self.from_unit, self.to_unit)
        elif self.from_unit or self.to_unit:
            raise ValueError("from_unit 與 to_unit 只適用於 convert_unit")
        return self


class FilterV2Params(Params):
    condition: Expr


class ProjectParams(Params):
    columns: list[str] = Field(min_length=1)
    rename: dict[str, str] = Field(default_factory=dict)


DATE_FORMATS = {"YYYY-MM": "%Y-%m", "YYYY-MM-DD": "%Y-%m-%d", "YYYY/MM/DD": "%Y/%m/%d",
                "DD/MM/YYYY": "%d/%m/%Y", "MM/DD/YYYY": "%m/%d/%Y"}
QUARTER_FORMATS = {"YYYYQn", "YYYYQq"}


class CastItem(Params):
    column: str
    dtype: Literal["number", "date", "text", "boolean"]
    output: str
    format: str | None = Field(default=None, description=(
        "dtype=date 時是原文字的日期寫法；dtype=text 時是把日期欄位寫成文字的格式，例如 YYYY-MM"))
    errors: Literal["error", "null"] = "error"

    @model_validator(mode="after")
    def format_scope(self):
        if not self.format:
            return self
        if self.dtype not in ("date", "text"):
            raise ValueError("format 只適用於 dtype=date 或 text")
        if self.format not in {*DATE_FORMATS, *QUARTER_FORMATS}:
            literals = re.sub(r"%-?[A-Za-z]|[TZ]", "", self.format)
            if "%" not in self.format or re.search(r"[A-Za-z]", literals):
                raise ValueError(f"看不懂 format「{self.format}」；請用 {'、'.join(DATE_FORMATS)}、YYYYQn "
                                 "或 %d/%m/%Y %H:%M 這類代碼")
        return self


class CastParams(Params):
    casts: list[CastItem] = Field(min_length=1, max_length=30)


class DeriveParams(Params):
    columns: dict[str, Expr] = Field(min_length=1, max_length=30)


class DateOperation(Params):
    column: str
    operation: Literal["bucket", "year", "quarter", "month", "period_ordinal", "shift", "distance"]
    output: str
    grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    periods: int = Field(default=1, ge=-1200, le=1200)
    other_column: str | None = None

    @model_validator(mode="after")
    def operation_fields(self):
        if self.operation in ("bucket", "period_ordinal", "shift", "distance") and not self.grain:
            raise ValueError(f"date {self.operation} 需要 grain")
        if self.operation == "distance" and not self.other_column:
            raise ValueError("date distance 需要 other_column")
        return self


class DateV2Params(Params):
    operations: list[DateOperation] = Field(min_length=1, max_length=20)


class FilterParams(Params):
    filters: list[FilterSpec] = Field(min_length=1)


class SelectParams(Params):
    columns: list[str] = Field(min_length=1)


class CountParams(Params):
    by: list[str]
    output: str


class Metric(Params):
    column: str | None = None
    operation: Literal["sum", "mean", "median", "min", "max", "std", "count", "nunique", "row_count"]
    output: str


class AggregateParams(Params):
    by: list[str]
    metrics: list[Metric] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def metric_columns(self):
        for metric in self.metrics:
            if metric.operation != "row_count" and not metric.column:
                raise ValueError(f"{metric.operation} 需要 column")
        return self


class WindowParams(Params):
    column: str
    operation: Literal["lag", "lead", "diff", "growth", "cumsum", "rolling_sum", "rolling_mean"] = Field(
        description=(
            "視窗運算；growth 已直接輸出百分點，公式為 "
            "(current - previous) / previous * 100，不可再乘以 100"
        )
    )
    by: list[str] = Field(default_factory=list)
    order_by: str
    ascending: bool = Field(
        default=True,
        description=(
            "各組內 order_by 的方向；true 由小到大（最早在前），false 由大到小（最大或最晚在前）。"
            "window 會自行重新排序，先前的 sort 步驟不影響計算"
        ),
    )
    output: str
    periods: int = Field(default=1, ge=1, le=12)
    window: int = Field(default=3, ge=1, le=100)
    min_periods: int = Field(default=1, ge=1, le=100)
    # The policy is fixed: a window without a prior row yields a missing value.
    # Accept JSON null as well as the legacy string literal because both express
    # that same non-configurable policy in structured model output.
    first: Literal["null"] | None = "null"
    require_consecutive: bool = False
    period_grain: Literal["day", "week", "month", "quarter", "year"] | None = None

    @model_validator(mode="after")
    def window_policy(self):
        if self.min_periods > self.window:
            raise ValueError("min_periods 不可大於 window")
        if self.require_consecutive and not self.ascending:
            raise ValueError("require_consecutive 只適用於由早到晚排序（ascending=true）")
        return self


class MeltParams(Params):
    id_vars: list[str]
    value_vars: list[str] = Field(min_length=1, max_length=30)
    variable: str = "indicator"
    value: str = "value"


class JoinParams(Params):
    on: list[str] | None = Field(default=None, min_length=1)
    left_on: list[str] | None = Field(default=None, min_length=1)
    right_on: list[str] | None = Field(default=None, min_length=1)
    how: Literal["left", "inner", "full"] = "left"
    cardinality: Literal["one_to_one", "many_to_one", "one_to_many"] = "many_to_one"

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


class UnionParams(Params):
    columns: list[str] = Field(min_length=1)


class ReshapeParams(Params):
    operation: Literal["melt", "pivot"]
    id_vars: list[str] = Field(default_factory=list)
    value_vars: list[str] = Field(default_factory=list)
    variable: str = "variable"
    value: str = "value"
    index: list[str] = Field(default_factory=list)
    columns: str | None = None
    values: str | None = None

    @model_validator(mode="after")
    def reshape_fields(self):
        if self.operation == "melt" and not self.value_vars:
            raise ValueError("melt 需要 value_vars")
        if self.operation == "pivot" and (not self.index or not self.columns or not self.values):
            raise ValueError("pivot 需要 index、columns、values")
        return self


class ConsecutiveCheck(Params):
    column: str
    by: list[str] = Field(default_factory=list)
    grain: Literal["day", "week", "month", "quarter", "year"]


class AssertParams(Params):
    unique: list[list[str]] = Field(default_factory=list)
    non_null: list[str] = Field(default_factory=list)
    binary: list[str] = Field(default_factory=list)
    ranges: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    consecutive: list[ConsecutiveCheck] = Field(default_factory=list)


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
    "date_bucket": (DateParams, "嘗試將日期或日期文字轉成指定期間起始日期；YYYYQn 會依季度解析"),
    "correlation": (CorrelationParams, "Pearson 成對有效觀測；輸出 variable_x/variable_y/correlation"),
    "shift": (ShiftParams, "依 order_by 排序後，取每組前 periods 筆值；是相鄰觀測，不保證相鄰日曆期間"),
    "broadcast": (BroadcastParams, "第二輸入必須恰好一列，將全體彙總值附加到第一輸入每列；兩表欄名不能重複，產生總計時須使用不同的 output 名稱"),
    "numeric_bucket": (BucketParams, "數值依明確邊界或指定數量的分位數分箱；缺值不補零，實際邊界記錄於限制"),
    "distribution": (DistributionParams, "按 by 計算每數值欄的有效數、平均、標準差、最小值、四分位數、中位數與最大值；輸出 measure/panel/n/mean/std/min/q1/median/q3/max，保留分組缺值"),
    "drop_null": (DropNullParams, "明確排除指定欄位缺值列，回報排除列數；不改寫未知事件"),
    "rename": (RenameParams, "依明確欄名映射建立欄位別名，不改變觀測或欄位業務意義"),
    "check_data": (CheckDataParams, "在已套用母體與合併後核對數值型別、二元事件與禁止缺值條件；不改變資料列"),
}

TOOLS_V2 = {
    "filter": (FilterV2Params, "依型別化條件樹篩選；支援 AND、OR、NOT、比較、空值與文字包含"),
    "project": (ProjectParams, "選欄並改名；輸出欄名必須唯一"),
    "cast": (CastParams, ("轉換數值、日期、文字或布林；失敗可報錯或保留空值。日期文字轉日期用 dtype=date，format 填原文字的寫法；"
             "日期欄位要輸出成 YYYY-MM 等文字用 dtype=text，format 填要輸出的寫法（日期型別本身無法只保留年月）。"
             "format 可用 YYYY-MM、YYYY-MM-DD、YYYY/MM/DD、DD/MM/YYYY、MM/DD/YYYY、YYYYQn 或 %d/%m/%Y %H:%M 這類代碼")),
    "derive": (DeriveParams, ("使用受限公式樹建立欄位；支援四則、比較、布林、文字 contains/starts_with/concat、coalesce；case_when args 為 condition,value,...,else，總數必須是奇數；"
               "convert_unit 換算單位，一個 args 加 from_unit、to_unit，倍數由程式計算，例如仟元換億元、分鐘換小時，"
               "也可用於仟元/坪這類單價")),
    "date": (DateV2Params, "日期分桶、擷取年季月、日曆期間位移或計算期間距離"),
    "aggregate": (AggregateParams, "分組彙總；row_count 計算資料列數，若附帶 column 會忽略；count 才計算指定欄位的非空值，兩者明確區分。min/max 也可用於日期（最早／最晚）與文字（依字元順序），其他統計只接受數值"),
    "window": (WindowParams, "依分組與排序計算 lag/lead/diff/growth/累計/固定列數滾動統計；lag/lead 可取任何型別的欄位，其餘只接受數值；growth 直接輸出 (current-previous)/previous*100 的百分點，不可再乘以 100。各組內依 order_by 重新排序，方向由 ascending 決定，預設由小到大，先前的 sort 無效；最高值在前的名次或累計須設 ascending=false"),
    "join": (JoinParams, "按明確鍵與基數 inner/left/full 合併；空鍵不匹配且拒絕未聲明多對多"),
    "broadcast": (BroadcastParams, "將一列總計附加至另一表"),
    "union": (UnionParams, "依指定同名且型別相容欄位合併資料列"),
    "reshape": (ReshapeParams, "melt 或無重複鍵的 pivot"),
    "sort": (SortParams, "明確排序資料列"),
    "limit": (LimitParams, "只用於使用者要求的排名或抽樣"),
    "bin": (BucketParams, "固定邊界或分位數分箱；保留所有資料列，來源缺值或固定邊界外的分箱結果為空，需排除時另用 filter"),
    "distribution": (DistributionParams, "依分組產生全量資料的描述統計摘要"),
    "correlation": (CorrelationParams, "計算 Pearson 成對有效觀測相關係數"),
    "assert": (AssertParams, "核對唯一、非空、二元、範圍及連續期間；失敗會中止分析。只有需求規定違反時應中止才使用 non_null；缺值政策要求保留資料列時不可對該欄設 non_null"),
}


def catalog(version: int = 2) -> dict[str, Any]:
    tools = TOOLS_V2 if version == 2 else TOOLS
    return {name: {"description": description, "parameters": schema.model_json_schema(),
                   "input_tables": 2 if name in ("join", "broadcast", "union") else 1}
            for name, (schema, description) in tools.items()}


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
    if any(not name.strip() for name in names) or len(names) != len(set(names)):
        raise ValueError("輸出欄位不可空白或重複")
    taken = sorted(columns.intersection(names))
    if taken:
        raise ValueError(f"輸出欄位不可覆寫既有欄位：{'、'.join(taken)}。請用新的欄名輸出，"
                         "再以 project 只保留新欄位並用 rename 改回需要的名稱")


def _expr_columns(expr: Expr) -> set[str]:
    found = {expr.column} if expr.op == "column" and expr.column else set()
    for child in expr.args:
        found |= _expr_columns(child)
    return found


def _conversions(expr: Expr) -> list[str]:
    own = [describe(expr.from_unit or "", expr.to_unit or "")] if expr.op == "convert_unit" else []
    return own + [note for child in expr.args for note in _conversions(child)]


def _expand_null_checks(node: Any) -> Any:
    if isinstance(node, list):
        return [_expand_null_checks(item) for item in node]
    if not isinstance(node, dict):
        return node
    if node.get("op") == "is_null" and node.get("column") and not node.get("args") and node.get("value") is None:
        return {"op": "is_null", "args": [{"op": "column", "column": node["column"]}]}
    return {key: _expand_null_checks(value) for key, value in node.items()}


def expand_null_checks(workflow: ToolWorkflow) -> ToolWorkflow:
    """Write {"op": "is_null", "column": c} in full as is_null(column c).

    Planners often use this short form. It has one possible meaning, so rewriting it
    saves a planning attempt without changing the plan.
    """
    steps = [step.model_copy(update={"parameters": _expand_null_checks(step.parameters)})
             for step in workflow.steps]
    return workflow.model_copy(update={"steps": steps})


def _percent_columns(step, inputs: list[set[str]]) -> set[str]:
    """Columns of this step's result that hold percent points produced by window growth."""
    p, known = step.parameters, inputs[0]
    if step.tool == "window":
        percent = p["operation"] == "growth" or (p["operation"] in ("lag", "lead") and p["column"] in known)
        return known | {p["output"]} if percent else known - {p["output"]}
    if step.tool == "project":
        renamed = p.get("rename") or {}
        return {renamed.get(name, name) for name in p["columns"] if name in known}
    if step.tool == "derive":
        copies = {name for name, expr in p["columns"].items()
                  if expr.get("op") == "column" and expr.get("column") in known}
        return (known - set(p["columns"])) | copies
    if step.tool == "reshape" and p["operation"] == "melt":
        melted = {p.get("value", "value")} if set(p["value_vars"]) <= known else set()
        return (known & set(p.get("id_vars") or [])) | melted
    if step.tool in ("join", "broadcast"):
        return known | inputs[1]
    if step.tool == "union":
        return known & inputs[1] & set(p["columns"])
    if step.tool in ("sort", "filter", "limit", "assert"):
        return known
    return set()


def mark_growth_axes(workflow: ToolWorkflow) -> ToolWorkflow:
    """Show a percent axis when a chart's Y column comes straight from window growth.

    That tool always returns percent points, so percent=false has no other meaning there. Left
    alone, it passes the plan review and is rejected by the final review after the user approved.
    """
    percent: dict[str, set[str]] = {}
    for step in workflow.steps:
        percent[step.id] = _percent_columns(step, [percent.get(ref, set()) for ref in step.inputs])
    outputs = [output.model_copy(update={"percent": True})
               if output.y in percent.get(output.source, set()) and output.chart_type not in ("table", "pivot", "pie")
               else output for output in workflow.outputs]
    return workflow.model_copy(update={"outputs": outputs})


def _month_notation(column: str, table: str, steps: dict[str, ToolStep]) -> str | None:
    """How to write a date column whose days nobody recorded, because it was read or bucketed as months.

    None when it may hold real days, or when that cannot be followed back to one step.
    """
    while table in steps:
        step = steps[table]
        p = step.parameters
        table = step.inputs[0]
        if step.tool == "cast":
            if item := next((item for item in p["casts"] if item["output"] == column), None):
                notation = item.get("format") or ""
                spelled = DATE_FORMATS.get(notation, notation)
                monthly = "%m" in spelled and not re.search("%-?[dejcxDFsuwaA]", spelled)
                return notation if item["dtype"] == "date" and (monthly or notation in QUARTER_FORMATS) else None
        elif step.tool == "date":
            if item := next((item for item in p["operations"] if item["output"] == column), None):
                return "YYYY-MM" if item["operation"] == "bucket" and item.get("grain") == "month" else None
        elif step.tool == "project":
            column = {new: old for old, new in (p.get("rename") or {}).items()}.get(column, column)
        elif step.tool == "aggregate":
            if column not in p["by"]:
                return None
        elif step.tool == "derive":
            if column in p["columns"]:
                return None
        elif step.tool in ("window", "bin"):
            if column == p["output"]:
                return None
        elif step.tool not in ("filter", "sort", "limit", "assert"):
            return None
    return None


def tidy_tables(workflow: ToolWorkflow, intent, schemas: dict[str, Any]) -> ToolWorkflow:
    """Show tables the way the user asked, which the final review would otherwise reject after the approval.

    - Date copies of a named column go: plans parse `month` into `month_date` to sort by, then sometimes
      leave it in. Any other extra column stays, as the answer may rely on it.
    - Named columns come in the order the user listed them.
    - A date that only knows its month is written like one, not as midnight on the first.
    """
    named = {item.id: item.output_columns for item in intent.requirements}
    steps, outputs, tidied = list(workflow.steps), [], {}
    by_id = {step.id: step for step in steps}
    taken = {*by_id, *schemas}

    def add(tool: str, source: str, parameters: dict[str, Any], purpose: str) -> str:
        identifier = next(name for name in (f"named_columns_{number}" for number in range(1, 100)) if name not in taken)
        taken.add(identifier)
        steps.append(ToolStep(id=identifier, tool=tool, inputs=[source], parameters=parameters, purpose=purpose))
        return identifier

    for output in workflow.outputs:
        fields = schemas[output.source]["fields"]
        wanted = [named.get(item) or [] for item in output.requirement_ids]
        order = [name for name in dict.fromkeys(name for columns in wanted for name in columns) if name in fields]
        used = {output.x, output.y, output.series, output.facet}
        helpers = {name for name, field in fields.items()
                   if wanted and all(wanted) and name not in {*order, *used}
                   and field["type"] == "date" and field["origins"]
                   and any(set(fields[other]["origins"]) == set(field["origins"]) for other in order)}
        columns = [name for name in fields if name not in helpers]
        notes = [f"移除未指定的輔助日期欄位：{'、'.join(sorted(helpers))}"] if helpers else []
        if [name for name in columns if name in order] != order:
            columns = order + [name for name in columns if name not in order]
            notes.append("依指定的順序排列欄位")
        months = {name: notation for name in columns if fields[name]["type"] == "date"
                  and (notation := _month_notation(name, output.source, by_id))}
        if months:
            notes.append(f"只到月份或季度的日期不顯示日：{'、'.join(months)}")
        key = (output.source, tuple(columns))
        if output.chart_type != "table" or not notes or (key not in tidied and len(steps) > 46):
            outputs.append(output)
            continue
        if key not in tidied:
            source, purpose = output.source, "；".join(notes)
            texts = {name: next(text for text in (f"{name}_text{end}" for end in ("", *range(1, 100)))
                                if text not in fields) for name in months}
            if months:
                source = add("cast", source, {"casts": [
                    {"column": name, "dtype": "text", "output": texts[name], "format": notation, "errors": "error"}
                    for name, notation in months.items()]}, purpose)
            tidied[key] = add("project", source, {
                "columns": [texts.get(name, name) for name in columns],
                "rename": {text: name for name, text in texts.items()}}, purpose)
        outputs.append(output.model_copy(update={"source": tidied[key]}))
    return workflow.model_copy(update={"steps": steps, "outputs": outputs})


def _fills_own_nulls(name: str, expr: Expr) -> bool:
    """Whether expr only replaces the nulls of column `name` with a constant."""
    return (expr.op == "coalesce" and len(expr.args) == 2
            and expr.args[0].op == "column" and expr.args[0].column == name
            and expr.args[1].op == "literal" and expr.args[1].value is not None)


def _reads_outside_fill(name: str, expr: Expr, fill: Expr) -> bool:
    if expr == fill:
        return False
    return ((expr.op == "column" and expr.column == name)
            or any(_reads_outside_fill(name, child, fill) for child in expr.args))


def _derive_overwrites(columns: set[str], derived: dict[str, Expr]) -> set[str]:
    """Existing columns this derive may write back: null fills with one possible reading.

    If another formula in the step reads the column directly, it is unclear whether it
    means the values before or after the fill, so that stays an error.
    """
    return {name for name, expr in derived.items()
            if name in columns and _fills_own_nulls(name, expr)
            and not any(_reads_outside_fill(name, other, expr) for other in derived.values())}


def _read_from(column: str, target: str, date_format: str, table: str, steps: dict[str, Any]) -> bool:
    """Whether `column` is still the date an earlier cast read from `target` in this format.

    Only steps that keep both columns as they are may lie in between.
    """
    while table in steps:
        step = steps[table]
        p = step.parameters
        if step.tool == "cast":
            written = {item["output"]: item for item in p["casts"]}
            if target in written:
                return False
            if column in written:
                source = written[column]
                return (source["column"] == target and source["dtype"] == "date"
                        and source.get("format") == date_format)
        elif step.tool == "derive":
            if {column, target} & set(p["columns"]):
                return False
        elif step.tool == "project":
            if {column, target} & {*(p.get("rename") or {}), *(p.get("rename") or {}).values()}:
                return False
        elif step.tool not in ("filter", "date", "window", "sort", "limit", "bin", "assert"):
            return False
        table = step.inputs[0]
    return False


def _cast_overwrites(casts: list[CastItem], table: str, steps: dict[str, Any]) -> set[str]:
    """Existing columns this cast may write back, because nothing but the type or spelling changes.

    Either the column is converted itself, or it gets back the date that was read from it, in the
    same format: month -> month_date to calculate with, then month_date -> month to show. A text
    format on its own column could drop the day, so that stays an error.
    """
    allowed = set()
    for item in casts:
        if any(other.column == item.output for other in casts if other is not item):
            continue  # unclear whether the other item means the old or the new values
        if item.column == item.output:
            if item.dtype != "text" or not item.format:
                allowed.add(item.output)
        elif item.dtype == "text" and item.format and _read_from(
                item.column, item.output, item.format, table, steps):
            allowed.add(item.output)
    return allowed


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


def _sorted_descending(table: str, column: str, steps: dict[str, Any]) -> bool:
    """Does this table arrive sorted by column, largest first? A window would silently undo that."""
    while table in steps:
        step = steps[table]
        if step.tool == "sort":
            return column in step.parameters["by"] and step.parameters.get("ascending") is False
        if step.tool not in ("filter", "project", "cast", "derive", "date", "limit", "bin", "assert"):
            return False
        table = step.inputs[0]
    return False


def _validate_workflow(workflow: ToolWorkflow, source_columns: list[str] | dict[str, list[str]], intent: AnalysisIntent,
                       diagnostics: dict) -> None:
    sources = source_columns if isinstance(source_columns, dict) else {"source": source_columns}
    tables = {k: set(v) for k, v in sources.items()}
    registry = TOOLS_V2 if workflow.workflow_version == 2 else TOOLS
    ancestors: dict[str, set[str]] = {k: set() for k in sources}
    for step in workflow.steps:
        diagnostics.update(location=f"步驟 {step.id} ({step.tool})", step=step.model_dump(),
                           input_columns={ref: sorted(tables.get(ref, set())) for ref in step.inputs})
        if step.id in tables:
            raise ValueError(f"步驟 ID 重複或使用保留名稱：{step.id}")
        if step.tool not in registry:
            raise ValueError(f"workflow v{workflow.workflow_version} 不支援工具：{step.tool}")
        if len(step.inputs) != (2 if step.tool in ("join", "broadcast", "union") else 1):
            expected = 2 if step.tool in ("join", "broadcast", "union") else 1
            raise ValueError(f"{step.tool} 的輸入數量不正確：需要 {expected} 張表，實際 {len(step.inputs)}；"
                             "arithmetic 的 left/right 是同一張輸入表的欄位，不是兩張表")
        if any(ref not in tables for ref in step.inputs):
            raise ValueError(f"{step.id} 引用了不存在、尚未執行或循環依賴的輸入")
        try:
            p = registry[step.tool][0].model_validate(step.parameters)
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
        if isinstance(p, FilterV2Params):
            _require(cols, list(_expr_columns(p.condition)))
        elif isinstance(p, FilterParams):
            _require(cols, list(dict.fromkeys(f.column for f in p.filters)))
        elif isinstance(p, ProjectParams):
            _require(cols, p.columns)
            _require(cols, list(p.rename))
            if not set(p.rename) <= set(p.columns):
                raise ValueError("project 只能改名已選取的欄位")
            names = [p.rename.get(name, name) for name in p.columns]
            if len(names) != len(set(names)):
                raise ValueError("project 輸出欄名不可重複")
            cols = set(names)
        elif isinstance(p, CastParams):
            _require(cols, list(dict.fromkeys(item.column for item in p.casts)))
            rewritten = _cast_overwrites(p.casts, step.inputs[0], {item.id: item for item in workflow.steps})
            _new(cols - rewritten, [item.output for item in p.casts])
            cols |= {item.output for item in p.casts}
        elif isinstance(p, DeriveParams):
            _require(cols, list(set().union(*(_expr_columns(expr) for expr in p.columns.values()))))
            _new(cols - _derive_overwrites(cols, p.columns), list(p.columns))
            cols |= set(p.columns)
        elif isinstance(p, DateV2Params):
            _require(cols, list(dict.fromkeys(
                [item.column for item in p.operations]
                + [item.other_column for item in p.operations if item.other_column]
            )))
            _new(cols, [item.output for item in p.operations])
            cols |= {item.output for item in p.operations}
        elif isinstance(p, SelectParams):
            _require(cols, p.columns)
            cols = set(p.columns)
        elif isinstance(p, CountParams):
            _require(cols, p.by)
            _new(set(p.by), [p.output])
            cols = set(p.by + [p.output])
        elif isinstance(p, AggregateParams):
            _require(cols, p.by)
            _require(cols, list(dict.fromkeys(m.column for m in p.metrics if m.column)))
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
                                 "請用 project 移除或改名不需要的重複欄位。"
                                 "不可把指標改成 join 鍵來避開衝突")
            cols |= other
        elif isinstance(p, UnionParams):
            other = tables[step.inputs[1]]
            _require(cols, p.columns)
            _require(other, p.columns)
            cols = set(p.columns)
        elif isinstance(p, ReshapeParams):
            if p.operation == "melt":
                _require(cols, p.id_vars + p.value_vars)
                _new(cols, [p.variable, p.value])
                cols = set(p.id_vars + [p.variable, p.value])
            else:
                if not p.index or not p.columns or not p.values:
                    raise ValueError("pivot 需要 index、columns、values")
                _require(cols, p.index + [p.columns, p.values])
                cols = set(p.index + [p.columns, p.values])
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
        elif isinstance(p, WindowParams):
            _require(cols, list(dict.fromkeys([p.column, p.order_by, *p.by])))
            if p.require_consecutive and not p.period_grain:
                raise ValueError("require_consecutive=true 時必須指定 period_grain")
            if "ascending" not in step.parameters and _sorted_descending(
                    step.inputs[0], p.order_by, {item.id: item for item in workflow.steps}):
                raise ValueError(f"先前已將 {p.order_by} 由大到小排序，但 window 會自行重新排序且預設由小到大；"
                                 "請在 window 明列 ascending（由大到小為 false）")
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
        elif isinstance(p, AssertParams):
            names = [name for group in p.unique for name in group]
            names += p.non_null + p.binary + list(p.ranges)
            for item in p.consecutive:
                names += [item.column, *item.by]
            # The same column may legitimately participate in several
            # independent assertions (for example unique + non-null).
            _require(cols, list(dict.fromkeys(name for name in names if name)))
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
        if error is None and chart.chart_type not in ("histogram", "table") and not chart.y:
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
    unused = [step.id for step in workflow.steps if step.id not in used]
    if unused:
        raise ValueError(f"計畫包含不影響任何輸出的多餘步驟：{'、'.join(unused)}。若其結果是要在回答裡說明的數字，"
                         "請新增一個 chart_type=table 的 output 引用它，不要併入其他結果表；否則移除這些步驟")
    # A pivot turns data values into column names, which are unknown before execution.
    pivots = {step.id for step in workflow.steps
              if step.tool == "reshape" and step.parameters.get("operation") == "pivot"}
    if any(ancestors[chart.source] & pivots for chart in workflow.outputs):
        return
    for req in intent.requirements:
        named = set(getattr(req, "output_columns", []))
        closest = min((tables[chart.source] for chart in workflow.outputs), key=lambda cols: len(named - cols))
        if named - closest:
            raise ValueError(f"輸出表缺少使用者指定的欄名：{'、'.join(sorted(named - closest))}；"
                             f"目前欄名：{'、'.join(sorted(closest))}。請在輸出前用 project 的 rename 改成指定名稱")


def chart_specs(workflow: ToolWorkflow) -> list[ChartSpec]:
    return [ChartSpec(title=c.title, chart_type=c.chart_type, x=c.x, y=c.y, series=c.series,
                      rationale=f"使用步驟 {c.source} 的結果；" + workflow.explanation)
            for c in workflow.outputs]


def _bounded(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) > MAX_ROWS or frame.size > MAX_CELLS:
        raise ValueError("中間結果超過資源限制（100 萬列／400 萬儲存格）")
    return frame


def _eval_expr(expr: Expr, frame: pd.DataFrame):
    if expr.op == "column":
        if not expr.column:
            raise ValueError("column expression 缺少 column")
        return frame[expr.column]
    if expr.op == "literal":
        return expr.value
    args = [_eval_expr(child, frame) for child in expr.args]
    arity = {"not": 1, "is_null": 1, "convert_unit": 1, "contains": 2, "starts_with": 2}
    if expr.op in arity and len(args) != arity[expr.op]:
        raise ValueError(f"{expr.op} 需要 {arity[expr.op]} 個 args")
    if expr.op == "coalesce" and not args:
        raise ValueError("coalesce 至少需要一個 arg")
    if expr.op in ("and", "or") and len(args) < 2:
        raise ValueError(f"{expr.op} 至少需要兩個 args")
    if expr.op == "case_when" and (len(args) < 3 or len(args) % 2 == 0):
        raise ValueError("case_when 需要 condition/value 配對及最後一個 else")
    if expr.op not in {*arity, "coalesce", "case_when", "and", "or", "concat"} and len(args) != 2:
        raise ValueError(f"{expr.op} 需要兩個 args")
    if expr.op == "add": return args[0] + args[1]
    if expr.op == "subtract": return args[0] - args[1]
    if expr.op == "multiply": return args[0] * args[1]
    if expr.op == "divide":
        right = args[1].replace(0, np.nan) if isinstance(args[1], pd.Series) else np.nan if args[1] == 0 else args[1]
        return args[0] / right
    if expr.op == "convert_unit":
        ratio = factor(expr.from_unit or "", expr.to_unit or "")
        return args[0] * ratio.numerator / ratio.denominator
    if expr.op in ("eq", "ne") and (args[0] is None or args[1] is None):
        other = args[1] if args[0] is None else args[0]
        nulls = pd.isna(other)
        if expr.op == "eq":
            return nulls
        return ~nulls if isinstance(nulls, pd.Series) else not bool(nulls)
    if expr.op == "eq": return args[0] == args[1]
    if expr.op == "ne": return args[0] != args[1]
    if expr.op == "gt": return args[0] > args[1]
    if expr.op == "ge": return args[0] >= args[1]
    if expr.op == "lt": return args[0] < args[1]
    if expr.op == "le": return args[0] <= args[1]
    def boolean(value):
        if isinstance(value, pd.Series):
            return value.fillna(False).astype(bool)
        return pd.Series(bool(value), index=frame.index)

    if expr.op == "and":
        result = boolean(args[0])
        for value in args[1:]:
            result &= boolean(value)
        return result
    if expr.op == "or":
        result = boolean(args[0])
        for value in args[1:]:
            result |= boolean(value)
        return result
    if expr.op == "not": return ~boolean(args[0])
    if expr.op == "is_null": return pd.isna(args[0])
    if expr.op == "contains":
        text = args[0] if isinstance(args[0], pd.Series) else pd.Series(args[0], index=frame.index)
        return text.astype("string").str.contains(str(args[1]), regex=False, na=False)
    if expr.op == "starts_with":
        text = args[0] if isinstance(args[0], pd.Series) else pd.Series(args[0], index=frame.index)
        return text.astype("string").str.startswith(str(args[1]), na=False)
    if expr.op == "concat":
        def text(value):
            result = value if isinstance(value, pd.Series) else pd.Series(value, index=frame.index)
            return result.astype("string")

        result = text(args[0])
        for value in args[1:]:
            result = result + text(value)
        return result
    if expr.op == "coalesce":
        result = args[0].copy() if isinstance(args[0], pd.Series) else pd.Series(args[0], index=frame.index)
        for value in args[1:]:
            result = result.fillna(value)
        return result
    if expr.op == "case_when":
        result = args[-1] if isinstance(args[-1], pd.Series) else pd.Series(args[-1], index=frame.index)
        for index in range(len(args) - 3, -1, -2):
            yes = args[index + 1] if isinstance(args[index + 1], pd.Series) else pd.Series(
                args[index + 1], index=frame.index
            )
            result = yes.where(boolean(args[index]), result)
        return result
    raise ValueError(f"未知 expression：{expr.op}")


def _period_ordinals(series: pd.Series, grain: str) -> pd.Series:
    values, _ = parse_dates(series)
    aliases = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
    result = pd.Series(values.dt.to_period(aliases[grain]).astype("int64"), index=series.index)
    return result.mask(values.isna()).astype("Int64")


def _append_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack frames row-wise, letting all-null columns adopt the dtype of the other frames.

    pandas is deprecating the implicit version of this (all-NA entries skipped when picking
    the result dtype), so drop those columns first and restore the column order afterwards.
    """
    columns = list(frames[0].columns)
    trimmed = [frame.dropna(axis=1, how="all") if len(frame) else frame for frame in frames]
    return pd.concat(trimmed, ignore_index=True).reindex(columns=columns)


def apply_tool(tool: str, inputs: list[pd.DataFrame], parameters: dict, version: int = 1) -> tuple[pd.DataFrame, list[str]]:
    registry = TOOLS_V2 if version == 2 else TOOLS
    p = registry[tool][0].model_validate(parameters)
    df = inputs[0]
    notes: list[str] = []
    if isinstance(p, FilterV2Params):
        mask = _eval_expr(p.condition, df)
        if not isinstance(mask, pd.Series) or not pd.api.types.is_bool_dtype(mask):
            raise ValueError("filter condition 必須產生布林欄位")
        out = df.loc[mask.fillna(False)]
    elif isinstance(p, ProjectParams):
        out = df[p.columns].rename(columns=p.rename)
    elif isinstance(p, CastParams):
        out = df.copy()
        for item in p.casts:
            source = df[item.column]
            if item.dtype == "number":
                converted = pd.to_numeric(source, errors="coerce")
            elif item.dtype == "date":
                if item.format in QUARTER_FORMATS:
                    quarter_text = source.astype("string").str.strip()
                    parts = quarter_text.str.extract(r"^(\d{4})Q([1-4])$", flags=0)
                    converted = pd.to_datetime(
                        parts[0] + "-" + ((pd.to_numeric(parts[1], errors="coerce") - 1) * 3 + 1)
                        .astype("Int64").astype("string") + "-01",
                        errors="coerce",
                    )
                elif item.format:
                    converted = pd.to_datetime(
                        source, format=DATE_FORMATS.get(item.format, item.format), errors="coerce"
                    )
                else:
                    converted, _ = parse_dates(source)
            elif item.dtype == "boolean":
                mapping = {True: True, False: False, "1": True, "0": False,
                           "true": True, "false": False, "yes": True, "no": False}
                converted = source.map(
                    lambda value, choices=mapping: choices.get(
                        value if not isinstance(value, str) else value.strip().lower()
                    )
                )
            elif item.format:
                dates, _ = parse_dates(source)
                converted = (dates.dt.year.astype("Int64").astype("string") + "Q"
                             + dates.dt.quarter.astype("Int64").astype("string")
                             if item.format in QUARTER_FORMATS else
                             dates.dt.strftime(DATE_FORMATS.get(item.format, item.format)).astype("string"))
            else:
                converted = source.astype("string")
            invalid = int((source.notna() & pd.isna(converted)).sum())
            if source.notna().any() and pd.Series(converted).notna().sum() == 0:
                raise ValueError(f"{item.column} 全部非空值都無法轉成 {item.dtype}")
            if invalid and item.errors == "error":
                raise ValueError(f"{item.column} 有 {invalid} 筆無法轉成 {item.dtype}")
            if invalid:
                notes.append(f"{item.column} 有 {invalid} 筆無法轉成 {item.dtype}，保留空值")
            out[item.output] = converted
    elif isinstance(p, DeriveParams):
        out = df.copy()
        for name, expr in p.columns.items():
            result = _eval_expr(expr, out)
            out[name] = result.replace([np.inf, -np.inf], np.nan) if isinstance(result, pd.Series) else result
            notes += _conversions(expr)
        notes = list(dict.fromkeys(notes))
    elif isinstance(p, DateV2Params):
        out = df.copy()
        for item in p.operations:
            values, invalid = parse_dates(out[item.column])
            if invalid:
                notes.append(f"{item.column} 有 {invalid} 筆非空值無法解析日期，保留空值")
            if item.operation == "bucket":
                if not item.grain: raise ValueError("date bucket 需要 grain")
                aliases = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
                result = values.dt.to_period(aliases[item.grain]).dt.start_time
            elif item.operation == "year": result = values.dt.year.astype("Int64")
            elif item.operation == "quarter": result = values.dt.quarter.astype("Int64")
            elif item.operation == "month": result = values.dt.month.astype("Int64")
            elif item.operation == "period_ordinal":
                result = _period_ordinals(values, item.grain)
            elif item.operation == "shift":
                offsets = {"day": pd.DateOffset(days=item.periods),
                           "week": pd.DateOffset(weeks=item.periods),
                           "month": pd.DateOffset(months=item.periods),
                           "quarter": pd.DateOffset(months=3 * item.periods),
                           "year": pd.DateOffset(years=item.periods)}
                result = values + offsets[item.grain]
            else:
                result = (_period_ordinals(values, item.grain)
                          - _period_ordinals(out[item.other_column], item.grain)).astype("Int64")
            out[item.output] = result
    elif isinstance(p, FilterParams):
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
            if metric.operation == "row_count":
                result = grouped.size() if p.by else len(df)
                if not p.by: result = pd.Series([result])
                columns.append(pd.Series(result).rename(metric.output))
                continue
            source = df[metric.column]
            if metric.operation not in ("count", "nunique") and not pd.api.types.is_numeric_dtype(source):
                if metric.operation not in ("min", "max"):
                    raise ValueError(f"{metric.column} 必須是數值欄位")
                if not pd.api.types.is_datetime64_any_dtype(source):
                    if example := misordered_text(source):
                        raise ValueError(f"{metric.column} 是文字，依字元比大小會出錯（例如 {example}）；"
                                         "請先 cast 為日期或數值")
                    source = source.astype("string")
            values = source.groupby([df[name] for name in p.by], dropna=False, observed=True) if p.by else source
            if metric.operation in ("min", "max") and pd.api.types.is_string_dtype(source):
                # Plans use this to keep one row per id, which would hide rows that disagree.
                differing = int((values.nunique() > 1).sum()) if p.by else int(values.nunique() > 1)
                if differing:
                    notes.append(f"{metric.column} 有 {differing} 組含不同的值；{metric.operation} 依字元順序只取其中一個，"
                                 "其餘未顯示")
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
        right_null = inputs[1][inputs[1][right_keys].isna().any(axis=1)]
        right = inputs[1].dropna(subset=right_keys)
        valid_left = df.dropna(subset=left_keys)
        right_unique = not right.duplicated(right_keys).any()
        left_unique = not valid_left.duplicated(left_keys).any()
        if ((p.cardinality in ("many_to_one", "one_to_one") and not right_unique)
                or (p.cardinality in ("one_to_many", "one_to_one") and not left_unique)):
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
        out = df.merge(right, left_on=left_keys, right_on=right_keys,
                       how="outer" if p.how == "full" else p.how, validate=p.cardinality)
        if p.how == "full" and not right_null.empty:
            unmatched_nulls = pd.DataFrame(index=right_null.index, columns=out.columns)
            for column in right_null.columns:
                unmatched_nulls[column] = right_null[column]
            out = _append_rows([out, unmatched_nulls])
    elif isinstance(p, UnionParams):
        other = inputs[1]

        def union_kind(series):
            if series.isna().all():
                return "null"
            if pd.api.types.is_bool_dtype(series):
                return "boolean"
            if pd.api.types.is_numeric_dtype(series):
                return "number"
            if pd.api.types.is_datetime64_any_dtype(series):
                return "date"
            return "text"

        for column in p.columns:
            left_kind, right_kind = union_kind(df[column]), union_kind(other[column])
            if left_kind != right_kind and "null" not in (left_kind, right_kind):
                raise ValueError(f"union 欄位型別不相容：{column}")
        out = _append_rows([df[p.columns], other[p.columns]])
    elif isinstance(p, ReshapeParams):
        if p.operation == "melt":
            rows = len(df) * len(p.value_vars)
            if rows > MAX_ROWS or rows * (len(p.id_vars) + 2) > MAX_CELLS:
                raise ValueError("melt 超過中間結果資源限制")
            out = df.melt(id_vars=p.id_vars, value_vars=p.value_vars,
                          var_name=p.variable, value_name=p.value)
        else:
            keys = p.index + [p.columns]
            if df.duplicated(keys).any():
                raise ValueError("pivot 鍵重複；請先明確彙總")
            out = df.pivot(index=p.index, columns=p.columns, values=p.values).reset_index()
            out.columns = [str(name) for name in out.columns]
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
    elif isinstance(p, WindowParams):
        keys = [*p.by, p.order_by]
        if df.duplicated(keys).any():
            raise ValueError("同組排序鍵重複，window 無法確定順序；請先彙總")
        out = df.sort_values(keys, ascending=[*(True for _ in p.by), p.ascending]).copy()
        grouped = out.groupby(p.by, dropna=False, observed=True) if p.by else None
        values = grouped[p.column] if grouped is not None else out[p.column]
        if p.operation in ("lag", "diff", "growth"):
            previous = values.shift(p.periods)
            if p.require_consecutive:
                ordinal = _period_ordinals(out[p.order_by], p.period_grain)
                prior_ordinal = (out.assign(__period=ordinal).groupby(p.by, dropna=False, observed=True)["__period"].shift(p.periods)
                                 if p.by else ordinal.shift(p.periods))
                previous = previous.where(ordinal - prior_ordinal == p.periods)
            if p.operation == "lag": result = previous
            elif p.operation == "diff": result = out[p.column] - previous
            else: result = (out[p.column] - previous) / previous.replace(0, np.nan) * 100
        elif p.operation == "lead":
            result = values.shift(-p.periods)
            if p.require_consecutive:
                ordinal = _period_ordinals(out[p.order_by], p.period_grain)
                next_ordinal = (out.assign(__period=ordinal)
                                .groupby(p.by, dropna=False, observed=True)["__period"].shift(-p.periods)
                                if p.by else ordinal.shift(-p.periods))
                result = result.where(next_ordinal - ordinal == p.periods)
        elif p.operation == "cumsum": result = values.cumsum()
        else:
            roller = values.rolling(p.window, min_periods=p.min_periods)
            result = roller.sum() if p.operation == "rolling_sum" else roller.mean()
            if p.by:
                result = result.reset_index(level=p.by, drop=True)
        out[p.output] = pd.Series(result, index=out.index).replace([np.inf, -np.inf], np.nan)
        notes.append(f"window 依 {', '.join(p.by) or '全表'} 分組、{p.order_by} "
                     f"{'由小到大' if p.ascending else '由大到小'}排序執行 {p.operation}")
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
        _, invalid = parse_dates(df[p.column])
        out = df.assign(**{p.output: _date_bucket(df[p.column], p.grain)})
        missing = int(df[p.column].isna().sum())
        if invalid:
            notes.append(f"{p.column} 有 {invalid} 筆非空值無法轉成日期，保留為空值分組")
        if missing:
            notes.append(f"{p.column} 有 {missing} 筆缺值，保留為空值分組")
    elif isinstance(p, CorrelationParams):
        if any(not pd.api.types.is_numeric_dtype(df[col]) for col in p.columns):
            raise ValueError("相關分析只接受數值欄位")
        matrix = df[p.columns].corr(method=p.method)
        out = matrix.rename_axis("variable_x").reset_index().melt(
            id_vars="variable_x", var_name="variable_y", value_name="correlation")
        notes.append("Pearson 使用成對有效觀測；常數或共同觀測不足的配對保留空值；相關不代表因果")
    elif isinstance(p, AssertParams):
        for keys in p.unique:
            if df.duplicated(keys).any(): raise ValueError(f"唯一鍵重複：{keys}")
        for name in p.non_null:
            if df[name].isna().any(): raise ValueError(f"{name} 含空值")
        for name in p.binary:
            if not df[name].dropna().isin([0, 1, True, False]).all(): raise ValueError(f"{name} 不是二元值")
        for name, (low, high) in p.ranges.items():
            if low is not None and (df[name].dropna() < low).any(): raise ValueError(f"{name} 小於允許範圍")
            if high is not None and (df[name].dropna() > high).any(): raise ValueError(f"{name} 大於允許範圍")
        for check in p.consecutive:
            column, by, grain = check.column, check.by, check.grain
            ordinal = _period_ordinals(df[column], grain)
            if ordinal.isna().any():
                raise ValueError(f"{column} 含空值或無法解析的期間")
            ordered = df.assign(__ordinal=ordinal).sort_values([*by, "__ordinal"])
            diffs = ordered.groupby(by, dropna=False)["__ordinal"].diff() if by else ordered["__ordinal"].diff()
            if not diffs.dropna().eq(1).all(): raise ValueError(f"{column} 存在不連續期間")
        out = df
    else:
        raise TypeError("未知工具")
    return _bounded(out.copy()), notes


def table_summary(frame: pd.DataFrame, show_rows: bool) -> dict:
    summary: dict[str, Any] = {"rows": len(frame), "columns": [
        {"name": str(col), "dtype": str(frame[col].dtype), "missing": int(frame[col].isna().sum())}
        for col in frame.columns]}
    # Intermediate steps show rows only once aggregated. Output tables always do: the
    # explanation call sends the same first rows after the review passes.
    if show_rows:
        summary["sample"] = records(frame, 8)
    return summary


ANSWER_ROWS = 8


def column_extremes(frame: pd.DataFrame) -> dict[str, Any]:
    """The rows holding each numeric column's highest and lowest value, for the written answer.

    The answer step sees only the first ANSWER_ROWS rows, and it misreads even a table it sees whole:
    with three rows and two numeric columns it has named one row highest in both.
    """
    numeric = [column for column in frame.columns
               if pd.api.types.is_numeric_dtype(frame[column])
               and not pd.api.types.is_bool_dtype(frame[column]) and frame[column].notna().any()]
    found: dict[str, Any] = {"columns": []}
    for column in numeric[:10]:
        entry: dict[str, Any] = {"column": str(column)}
        for name, value in (("highest", frame[column].max()), ("lowest", frame[column].min())):
            rows = frame[frame[column].eq(value)]
            entry[name] = {"row_count": len(rows), "rows": records(rows, 3)}
        found["columns"].append(entry)
    if len(numeric) > 10:
        found["not_computed"] = [str(column) for column in numeric[10:]]
    return found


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


def execute_workflow(frame: pd.DataFrame | dict[str, pd.DataFrame], workflow: ToolWorkflow, review=None, progress=None, *, final_review=None, source_labels: dict[str, str] | None = None):
    check_deadline()
    sources = frame if isinstance(frame, dict) else {"source": frame}
    tables = {name: _bounded(data) for name, data in sources.items()}
    if sum(data.size for data in tables.values()) > 12_000_000:
        raise ValueError("多來源合計超過 1,200 萬儲存格")
    source_rows = {name: len(data) for name, data in sources.items()}
    aggregated = {name: False for name in sources}
    lineage = {name: {name} for name in sources}
    report: list[ExecutionRecord] = []
    notes: list[str] = []
    remaining = {name: 0 for name in [*sources, *(step.id for step in workflow.steps)]}
    for step in workflow.steps:
        check_deadline()
        for ref in step.inputs:
            remaining[ref] = remaining.get(ref, 0) + 1
    for output in workflow.outputs:
        remaining[output.source] = remaining.get(output.source, 0) + 1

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
                result, warnings = apply_tool(step.tool, [tables[i] for i in step.inputs], step.parameters,
                                              workflow.workflow_version)
                trace.update(table_summary(result, step.tool in ("aggregate", "group_count", "correlation", "distribution")))
            consumed = {ref: step.inputs.count(ref) for ref in set(step.inputs)}
            retained_size = sum(
                table.size for ref, table in tables.items()
                if remaining.get(ref, 0) - consumed.get(ref, 0) > 0
            )
            if retained_size + result.size > 12_000_000:
                raise ValueError("計畫保留的中間結果超過 1,200 萬儲存格，請簡化計畫")
            aggregated[step.id] = (step.tool in ("aggregate", "group_count", "correlation", "distribution")
                                   or all(aggregated[i] for i in step.inputs))
            entry.summary = table_summary(result, aggregated[step.id])
            entry.summary["inputs"] = {
                ref: table_summary(tables[ref], aggregated[ref]) for ref in step.inputs}
            entry.summary["limitations"] = warnings
            # Stored v1 workflows retain their historical execution behavior.
            # New v2 DAGs deliberately have no per-step model calls.
            if workflow.workflow_version == 1 and review is not None:
                entry.status = "reviewing"
                publish()
                entry.review = review(step, entry.summary, [item.model_dump(mode="json") for item in report[:-1]])
                if not entry.review.approved:
                    raise ValueError(f"Agent 未確認步驟 {step.id}：{entry.review.reason}。請修改需求並重新確認計畫")
            tables[step.id] = result
            lineage[step.id] = set().union(*(lineage[ref] for ref in step.inputs))
            for ref in step.inputs:
                remaining[ref] -= 1
                if remaining[ref] == 0:
                    tables.pop(ref, None)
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
        check_deadline()
        outputs = []
        for output in workflow.outputs:
            result = table_summary(tables[output.source], show_rows=True)
            if len(tables[output.source]) > ANSWER_ROWS:
                # Names only: the review learns what the answer step will know, not the rows.
                result["extremes_given_to_answer"] = [
                    entry["column"] for entry in column_extremes(tables[output.source])["columns"]]
            outputs.append({"output": output.model_dump(), "result": result})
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
        check_deadline()
        data = tables[output.source]
        if data.empty:
            raise ValueError(f"{output.title} 沒有可呈現的資料")
        if len(data) > 5000:
            raise ValueError("圖表結果超過 5,000 列；請先彙總或明確要求抽樣")
        if output.y and not pd.api.types.is_numeric_dtype(data[output.y]):
            raise ValueError("圖表 Y 欄位必須是數值")
        # Keep stable references in the plan/table; human-readable source names in the chart.
        def display_label(label):
            for source, name in (source_labels or {}).items():
                label = label.replace(f"{source}::", f"{name} · ")
            return label

        if output.chart_type == "box" and {"q1", "median", "q3", "n"}.issubset(data.columns):
            fig = distribution_figure(data, output)
        elif output.chart_type == "pivot":
            matrix = data.pivot(index=output.x, columns=output.series, values=output.y)
            fig = px.imshow(matrix, text_auto=True, title=output.title)
        elif output.chart_type == "pie":
            fig = px.pie(data, names=output.x, values=output.y, title=output.title)
        elif output.chart_type == "table":
            fig = go.Figure(data=[go.Table(
                header={"values": [display_label(str(column)) for column in data.columns]},
                cells={"values": [data[column].tolist() for column in data.columns]},
            )])
            fig.update_layout(title=output.title)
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
        for axis in ("xaxis", "yaxis"):
            title = getattr(fig.layout, axis).title.text
            if title:
                getattr(fig.layout, axis).title.text = display_label(title)
        if fig.layout.legend.title.text:
            fig.layout.legend.title.text = display_label(fig.layout.legend.title.text)
        for trace in fig.data:
            if getattr(trace, "hovertemplate", None):
                trace.hovertemplate = display_label(trace.hovertemplate)
        fig.update_layout(template="plotly_white")
        if output.percent and output.chart_type not in ("pivot", "pie", "table"):
            fig.update_yaxes(ticksuffix="%")
        identifier = uuid.uuid4().hex
        data.to_csv(DATA_DIR / f"chart-{identifier}.csv", index=False, encoding="utf-8-sig")
        output_source_rows = {name: rows for name, rows in source_rows.items() if name in lineage[output.source]}
        summary = {"rows": len(data), "source_rows": sum(output_source_rows.values()),
                   "source_row_counts": output_source_rows, "workflow_source": output.source,
                   "percent": output.percent}
        if len(data) > 1:
            summary["extremes"] = column_extremes(data)
        charts.append(ChartResult(id=identifier, title=output.title, figure=json.loads(fig.to_json()),
                                  table=records(data, 200), summary=summary))
    return charts, list(dict.fromkeys(notes)), report
