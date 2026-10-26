"""Tool capabilities and deterministic checks for intent-preserving plans."""

import math
from typing import Any

import pandas as pd

from backend.analysis import validate_chart_data
from backend.models import (
    AnalysisIntent,
    AnalysisRequirement,
    ChartSpec,
    DatasetProfile,
    PlanningIssue,
    ToolProposal,
    ToolSelection,
)

MAX_ATTEMPTS = 3
AGGREGATIONS = ("none", "sum", "mean", "median", "count")
TRANSFORMS = ("none", "share", "growth", "rate")
DATE_GRAINS = ("day", "week", "month", "quarter", "year")
PRESENTATIONS = {
    "comparison": ("bar", "line", "pie", "pivot"),
    "trend": ("line", "bar"),
    "distribution": ("histogram", "box", "bar", "pie"),
    "indicator_distribution": ("bar", "pivot"),
    "relationship": ("scatter",),
    "correlation": ("heatmap",),
}
PRESENTATION_ALIASES = {
    "長條圖": "bar", "折線圖": "line", "圓餅圖": "pie", "散點圖": "scatter",
    "直方圖": "histogram", "箱形圖": "box", "相關熱圖": "heatmap", "交叉表": "pivot",
    "stacked_bar": "stacked_bar", "堆疊長條圖": "stacked_bar",
}


def tool_catalog() -> dict[str, Any]:
    return {
        "calculations": {"aggregation": AGGREGATIONS, "transform": TRANSFORMS,
                         "correlation": "Pearson", "date_grain": DATE_GRAINS},
        "presentations": PRESENTATIONS,
        "limits": ["每個需求對應一張圖，總共最多三張；representative 模式可從候選問題選擇 1 至 3 項並說明取捨",
                   "分組最多兩維；兩維只支援 bar/line/pivot",
                   "兩維必須彙總且不支援 share/growth/rate", "rate 使用 count、rate_filter、單維 bar/line",
                   "correlation 使用 heatmap、measures 對應 columns，不先彙總或轉換",
                   "relationship 使用 scatter，兩個 measures 對應 x/y，不彙總",
                   "數值 distribution 不彙總：無分組用 histogram(x=measure)，單維分組用 box(x=dimension,y=measure)",
                   "類別 distribution：一個 dimension、measures=[]、aggregation=count，使用 bar/pie；transform 可為 none/share",
                   ("寬表二元指標的交叉分布：indicator_distribution 使用一個分組 dimension、"
                    "多個 0/1 measures、aggregation=sum，使用 bar/pivot"),
                   "類別分布會排除缺值並回報缺值筆數；不可將分布圖說成完整的缺值分析",
                   "comparison/trend 的 dimensions 依序對應 x/series，measure 對應 y；count 的 y=null",
                   "growth 依排序後相鄰期間計算，不支援同比、預測或信賴區間", "top_n 最多 50"],
    }


def data_summary(frame: pd.DataFrame, profile: DatasetProfile) -> dict[str, Any]:
    """Bounded summaries of the full dataset; no raw dataset in the model context."""
    columns = []
    for column in profile.columns:
        entry = column.model_dump()
        values = frame[column.name].dropna()
        entry["non_null_count"] = len(values)
        entry["non_null_unique"] = bool(not values.duplicated().any())
        entry["duplicate_non_null_count"] = len(values) - values.nunique()
        if not values.empty and column.dtype == "number":
            finite = values.replace([float("inf"), float("-inf")], float("nan")).dropna()
            if not finite.empty:
                stats = {"min": finite.min(), "max": finite.max(), "median": finite.median()}
                entry["statistics"] = {key: float(value) if math.isfinite(float(value)) else None
                                       for key, value in stats.items()}
        elif not values.empty and column.dtype == "date":
            entry["range"] = [str(values.min()), str(values.max())]
        if column.dtype == "text" or column.role == "category":
            entry["top_values"] = [{"value": str(value), "count": int(count)}
                                   for value, count in values.value_counts().head(5).items()]
        columns.append(entry)
    return {"name": profile.name, "description": profile.description, "row_count": profile.rows, "columns": columns}


def presentation_name(value: str | None) -> str | None:
    return PRESENTATION_ALIASES.get(value, value) if value else None


def categorical_distribution(req: AnalysisRequirement) -> bool:
    return (req.kind == "distribution" and len(req.dimensions) == 1
            and not req.measures and req.aggregation == "count")


def normalize_distribution_dimensions(intent: AnalysisIntent) -> AnalysisIntent:
    """A numeric field's own distribution is not grouped by that same field."""
    intent = intent.model_copy(deep=True)
    for req in intent.requirements:
        if (req.kind == "distribution" and req.aggregation == "none" and req.transform == "none"
                and len(req.measures) == 1 and req.dimensions == req.measures):
            req.dimensions = []
    return intent


def normalize_cross_distributions(intent: AnalysisIntent, profile: DatasetProfile) -> AnalysisIntent:
    """Translate cross-distribution semantics into executable count specifications.

    Models often describe a two-way frequency table as a distribution with two
    dimensions.  Wide one-hot columns (for example TWF/HDF/PWF/OSF/RNF) need an
    explicit unpivot operation rather than being treated as five grouping levels.
    """
    intent = intent.model_copy(deep=True)
    columns = {column.name: column for column in profile.columns}
    indicator_words = ("各缺陷類型", "各故障類型", "各異常類型", "各錯誤類型",
                       "each defect type", "failure type", "defect type")
    context = " ".join([intent.goal, *intent.assumptions, *intent.data_limitations]).lower()

    def binary(column: Any) -> bool:
        return bool(column and column.dtype == "number" and column.unique <= 2
                    and set(column.sample).issubset(
                        {"0", "1", "0.0", "1.0", "False", "True"}))

    for req in intent.requirements:
        if (req.kind not in ("distribution", "comparison") or req.aggregation != "count"
                or req.transform != "none" or req.measures):
            continue
        if req.kind == "distribution" and len(req.dimensions) == 2:
            req.kind = "comparison"
            continue
        wording = f"{req.question} {context}".lower()
        if not any(word in wording for word in indicator_words) or not req.dimensions:
            continue
        indicator_names = req.dimensions[1:]
        if len(indicator_names) < 2 or not all(binary(columns.get(name)) for name in indicator_names):
            # Models sometimes invent a conceptual long-form dimension such as
            # "缺陷類型" while naming the real wide indicator columns in the question.
            indicator_names = [name for name, column in columns.items()
                               if binary(column) and name.lower() in wording]
        if len(indicator_names) < 2:
            continue
        req.kind = "indicator_distribution"
        req.measures = indicator_names
        req.dimensions = req.dimensions[:1]
        req.aggregation = "sum"
    return intent


def intent_issues(intent: AnalysisIntent, profile: DatasetProfile) -> list[PlanningIssue]:
    """Only this registry, never the LLM's assertions, establishes missing capabilities."""
    issues = []
    names = {column.name: column for column in profile.columns}
    if len(intent.requirements) > 3:
        issues.append(PlanningIssue(kind="missing_tool", message="目前單次分析最多支援三張圖，無法完整呈現所有需求"))
    ids = [req.id for req in intent.requirements]
    if len(set(ids)) != len(ids):
        issues.append(PlanningIssue(kind="invalid_plan", message="分析需求識別碼重複"))
    for req in intent.requirements:
        def add(kind: str, message: str, requirement_id: str = req.id) -> None:
            issues.append(PlanningIssue(kind=kind, requirement_id=requirement_id, message=message))

        columns = [*req.dimensions, *req.measures, *(f.column for f in req.filters)]
        if req.rate_filter:
            columns.append(req.rate_filter.column)
        missing = sorted(set(columns) - names.keys())
        if missing:
            add("data", f"資料缺少欄位：{', '.join(missing)}")
        if any(names[name].dtype != "number" for name in req.measures if name in names):
            add("data", "指標或相關分析需要數值欄位；請先確認欄位型別")
        if req.kind not in PRESENTATIONS:
            add("missing_tool", f"尚未提供「{req.kind}」分析工具，無法完成：{req.question}")
        if req.aggregation not in AGGREGATIONS:
            add("missing_tool", f"缺少「{req.aggregation}」統計計算工具")
        if req.transform not in TRANSFORMS:
            add("missing_tool", f"缺少「{req.transform}」計算工具")
        if len(req.dimensions) > 2:
            add("missing_tool", "缺少超過兩個分組維度的分析工具")
        if len(req.dimensions) == 2 and req.transform != "none":
            add("missing_tool", f"缺少雙維度分組後計算「{req.transform}」的工具；換圖型無法補足計算能力")
        if req.date_grain and req.date_grain not in DATE_GRAINS:
            add("missing_tool", f"缺少「{req.date_grain}」時間彙總工具")
        if req.date_grain and (not req.dimensions or req.dimensions[0] not in names
                               or names[req.dimensions[0]].dtype != "date"):
            add("data", "時間彙總需要第一個分組欄位為日期")
        if req.top_n and req.top_n > 50:
            add("missing_tool", "目前排名呈現最多支援前 50 項")
        requested = presentation_name(req.requested_presentation)
        supported = {item for values in PRESENTATIONS.values() for item in values} | {"stacked_bar"}
        if requested and requested not in supported:
            add("missing_tool", f"缺少使用者指定的「{req.requested_presentation}」呈現工具")
        if req.kind in ("comparison", "trend"):
            if not req.dimensions or len(req.measures) > 1:
                add("missing_tool", "目前比較／趨勢工具需要分組維度，且每項需求最多一個數值指標")
            if req.aggregation == "count" and req.measures:
                add("missing_tool", "目前 count 計算資料列筆數，不支援指定欄位的非空值計數")
            if req.aggregation != "count" and not req.measures:
                add("invalid_plan", "此分析缺少要計算的數值指標")
            if len(req.dimensions) == 2 and req.aggregation == "none":
                add("missing_tool", "雙維度比較目前需要彙總")
        elif req.kind == "indicator_distribution":
            if len(req.dimensions) != 1 or not req.measures:
                add("invalid_plan", "二元指標交叉分布需要一個分組欄位與至少一個 0/1 指標欄位")
            if req.aggregation != "sum" or req.transform != "none":
                add("missing_tool", "二元指標交叉分布目前使用加總計數，且不支援額外轉換")
            invalid = [name for name in req.measures if name in names and (
                names[name].dtype != "number" or names[name].unique > 2
                or not set(names[name].sample).issubset(
                    {"0", "1", "0.0", "1.0", "False", "True"}))]
            if invalid:
                add("data", f"二元指標欄位必須只包含 0/1：{', '.join(invalid)}")
            if req.top_n or req.date_grain or req.rate_filter:
                add("missing_tool", "二元指標交叉分布目前不支援排名、時間彙總或條件比例")
        elif categorical_distribution(req):
            if req.transform not in ("none", "share") or req.date_grain:
                add("missing_tool", "類別分布支援筆數與占比，不支援時間彙總或其他轉換")
        elif req.kind in ("distribution", "relationship", "correlation"):
            if req.aggregation != "none" or req.transform != "none":
                add("missing_tool", "目前分布、散點與相關工具不支援先彙總或額外轉換")
            expected = 2 if req.kind == "relationship" else 1
            if req.kind != "correlation" and len(req.measures) != expected:
                add("invalid_plan", f"{req.kind} 分析需要 {expected} 個數值欄位")
            if req.kind == "correlation" and len(req.measures) < 2:
                add("data", "相關矩陣至少需要兩個數值欄位")
            max_dimensions = 1 if req.kind == "distribution" else 0
            if len(req.dimensions) > max_dimensions:
                add("missing_tool", f"目前「{req.kind}」工具不支援指定的分組維度")
            if req.top_n or req.date_grain:
                add("missing_tool", f"目前「{req.kind}」流程不支援排名或時間彙總")
        if req.transform == "rate" and (req.aggregation != "count" or not req.rate_filter):
            add("invalid_plan", "比例需求必須定義分子條件，並使用資料列筆數作為分母")
        if req.rate_filter and req.transform != "rate":
            add("invalid_plan", "分子條件只能用於條件比例")
        if len(set(req.dimensions + req.measures)) != len(req.dimensions + req.measures):
            add("invalid_plan", "分組與指標欄位重複，請明確定義分析需求")
    return issues


def chart_for_requirement(req: AnalysisRequirement, chart_type: str) -> ChartSpec:
    """Compile analytical semantics without allowing a plot choice to rewrite them."""
    fields: dict[str, Any] = {
        "requirement_id": req.id, "title": req.question, "chart_type": chart_type,
        "aggregation": req.aggregation, "transform": req.transform, "filters": req.filters,
        "rate_filter": req.rate_filter, "date_grain": req.date_grain, "top_n": req.top_n,
    }
    if req.kind == "indicator_distribution":
        fields.update(x=req.dimensions[0], columns=req.measures, reshape="binary_indicators")
    elif req.kind == "correlation":
        fields["columns"] = req.measures
    elif req.kind == "relationship":
        fields.update(x=req.measures[0], y=req.measures[1])
    elif req.kind == "distribution":
        fields.update(x=req.dimensions[0] if req.dimensions else req.measures[0],
                      y=req.measures[0] if req.dimensions and req.measures else None)
    else:
        fields.update(x=req.dimensions[0], series=req.dimensions[1] if len(req.dimensions) > 1 else None,
                      y=req.measures[0] if req.measures else None)
    return ChartSpec(**fields)


class ToolSelectionError(ValueError):
    def __init__(self, issues: list[PlanningIssue]):
        self.issues = issues
        super().__init__("；".join(issue.message for issue in issues))


def compile_tool_selection(intent: AnalysisIntent, selection: ToolSelection,
                           profile: DatasetProfile) -> ToolProposal:
    """Build executable specs from the frozen intent, not a second set of model parameters."""
    requirements = {req.id: req for req in intent.requirements}
    unknown = [choice.requirement_id for choice in selection.charts if choice.requirement_id not in requirements]
    if unknown:
        raise ToolSelectionError([PlanningIssue(kind="invalid_plan", message=f"選用了不存在的候選問題：{', '.join(unknown)}")])
    if not selection.charts:
        return ToolProposal(explanation=selection.explanation)
    selected = intent.model_copy(update={"requirements": [requirements[c.requirement_id] for c in selection.charts]})
    issues = intent_issues(selected, profile)
    if issues:
        raise ToolSelectionError(issues)
    charts = []
    for choice in selection.charts:
        chart = chart_for_requirement(requirements[choice.requirement_id], choice.chart_type)
        chart.title = choice.title or chart.title
        chart.bar_mode = choice.bar_mode
        chart.rationale = choice.rationale
        charts.append(chart)
    return ToolProposal(charts=charts, explanation=selection.explanation)


def proposal_issues(intent: AnalysisIntent, charts: list[ChartSpec], frame: pd.DataFrame,
                    profile: DatasetProfile) -> list[PlanningIssue]:
    issues = []
    requirements = {req.id: req for req in intent.requirements}
    ids = [chart.requirement_id for chart in charts]
    coverage = (bool(ids) and len(ids) <= 3 and set(ids).issubset(requirements)
                if intent.selection_mode == "representative" else set(ids) == set(requirements))
    if len(ids) != len(set(ids)) or not coverage:
        message = ("探索方案只能選擇 1 至 3 項已列出的候選問題，且每項對應一張圖"
                   if intent.selection_mode == "representative" else "方案必須完整涵蓋每項分析需求，且每項對應一張圖")
        return [PlanningIssue(kind="intent_mismatch", message=message)]
    selected = intent.model_copy(update={"requirements": [requirements[key] for key in ids]})
    issues = intent_issues(selected, profile)
    if issues:
        return issues
    for chart in charts:
        req = requirements[chart.requirement_id]
        expected = chart_for_requirement(req, chart.chart_type)
        semantics = ("x", "y", "series", "columns", "reshape", "aggregation", "transform",
                     "rate_filter", "date_grain", "top_n")
        filters = lambda items: sorted((item.column, item.op, item.value) for item in items)
        changed = [field for field in semantics if getattr(chart, field) != getattr(expected, field)]
        if filters(chart.filters) != filters(req.filters):
            changed.append("filters")
        if changed:
            details = "; ".join(f"{field} 應為 {getattr(expected, field)!r}，實際為 {getattr(chart, field)!r}"
                                for field in changed)
            issues.append(PlanningIssue(kind="intent_mismatch", requirement_id=req.id,
                                        message=f"「{req.question}」未保留分析參數：{details}"))
            continue
        requested = presentation_name(req.requested_presentation)
        if requested and (chart.chart_type != ("bar" if requested == "stacked_bar" else requested)
                          or (requested == "stacked_bar" and chart.bar_mode != "stack")):
            issues.append(PlanningIssue(kind="intent_mismatch", requirement_id=req.id,
                                        message=f"必須保留使用者指定的呈現方式：{req.requested_presentation}"))
            continue
        valid = chart.chart_type in PRESENTATIONS[req.kind]
        valid = valid and (not chart.series or chart.chart_type in ("bar", "line", "pivot"))
        valid = valid and (chart.chart_type != "pivot" or bool(chart.series)
                           or req.kind == "indicator_distribution")
        valid = valid and (req.transform != "rate" or chart.chart_type in ("bar", "line"))
        if req.kind == "distribution":
            valid = valid and (chart.chart_type in ("bar", "pie") if categorical_distribution(req)
                               else chart.chart_type == ("box" if req.dimensions else "histogram"))
        if not valid:
            issues.append(PlanningIssue(kind="invalid_plan", requirement_id=req.id,
                                        message=f"{chart.chart_type} 工具不支援此分析需求的參數組合，請選擇相容圖型"))
            continue
        try:
            validate_chart_data(frame, chart, profile)
        except (ValueError, TypeError, KeyError) as exc:
            issues.append(PlanningIssue(kind="data", requirement_id=req.id, message=f"資料檢查未通過：{exc}"))
    return issues
