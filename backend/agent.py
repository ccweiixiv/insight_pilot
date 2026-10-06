import json
import logging
import os
import re
import sqlite3
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

from backend.analysis import execute_plan
from backend.config import DATA_DIR, DEMO_MODE, JEV_CONFIDENCE, JEV_ENABLED, OPENAI_MODEL
from backend.correlation import correlation_scope_notes, default_correlation_columns
from backend.metrics import timer
from backend.models import (
    AnalysisIntent,
    AnalysisPlan,
    AnalysisRequirement,
    AnalysisResult,
    ChartSpec,
    DatasetProfile,
    FilterSpec,
    PlanningAttempt,
    PlanningIssue,
    ToolProposal,
    ToolSelection,
)
from backend.plan_compat import upgrade_legacy_survival_rate
from backend.planning import (
    MAX_ATTEMPTS,
    ToolSelectionError,
    categorical_distribution,
    chart_for_requirement,
    compile_tool_selection,
    data_summary,
    intent_issues,
    normalize_distribution_dimensions,
    presentation_name,
    proposal_issues,
    tool_catalog,
)
from backend.storage import get_dataset, get_session

logger = logging.getLogger(__name__)


class AnalysisState(TypedDict, total=False):
    dataset_id: str
    session_id: str
    prompt: str
    plan: dict[str, Any]
    approved: bool
    result: dict[str, Any]
    intent: dict[str, Any]
    dataset_version: int
    proposal: dict[str, Any]
    attempts: list[dict[str, Any]]
    issues: list[dict[str, Any]]
    fingerprints: list[str]
    failure: str
    blocked_by_intent: bool


def _model() -> ChatOpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("尚未設定 OPENAI_API_KEY；可啟用 DEMO_MODE 先體驗流程")
    base_url = os.getenv("OPENAI_BASE_URL")
    return ChatOpenAI(model=OPENAI_MODEL, base_url=base_url or None, timeout=35, max_retries=1)


def _demo_plan(prompt: str, profile: DatasetProfile) -> AnalysisPlan:
    intent = _demo_intent(prompt, profile)
    return AnalysisPlan(goal=intent.goal, dataset_version=profile.version, intent=intent,
                        steps=[req.question for req in intent.requirements], charts=_demo_proposal(intent).charts)


def _latest_request(prompt: str) -> str:
    if "修改紀錄（依時間順序" not in prompt:
        return prompt.strip()
    return re.sub(r"^\d+\.\s*", "", prompt.rsplit("\n", 1)[-1]).strip()


def _correlation_request(prompt: str) -> bool:
    # A revision's latest instruction takes precedence over the original request.
    latest = _latest_request(prompt).lower()
    return any(term in latest for term in (
        "相關性", "相關係數", "相關矩陣", "相關熱圖", "correlation", "正/負相關", "正負相關"))


def _explicit_correlation_kind(prompt: str) -> str | None:
    """Read method constraints from user text, never from the model's own assumptions."""
    methods = {
        "spearman_correlation": r"spearman|斯皮[爾尔]曼|史皮[爾尔]曼|等級相關|秩相關|單調|monotonic|rank correlation",
        "kendall_correlation": r"kendall|肯[德達达]爾|肯德尔",
        "correlation": r"pearson|皮[爾尔]森|皮[爾尔]遜",
    }
    matches = []
    for kind, pattern in methods.items():
        for match in re.finditer(pattern, prompt, re.IGNORECASE):
            prefix = prompt[:match.start()]
            if re.search(r"(?:不要|不用|不使用|排除|除了|without|not)\s*(?:用|使用)?\s*$", prefix, re.IGNORECASE):
                continue
            matches.append((match.start(), kind))
    # Multiple explicitly requested methods must remain separate requirements.
    kinds = {kind for _, kind in matches}
    return next(iter(kinds)) if len(kinds) == 1 else None


def _plain_correlation_request(prompt: str, profile: DatasetProfile) -> bool:
    """Recognize only unqualified correlation requests; preserve all scoped/complex requests.

    A small full-match grammar is deliberate: substring matching would also match requests
    for rank/partial correlation, filtering, exclusions or comparisons between groups.
    """
    if not _correlation_request(prompt) or _mentioned_columns(prompt, profile):
        return False
    terms = (
        "請", "請問", "幫我", "想看", "看看", "查看", "分析", "比較", "交叉比較", "呈現", "顯示", "找出", "計算",
        "這份資料", "資料集", "資料", "全部數值欄位", "所有數值欄位", "所有", "全部", "各", "數值", "欄位", "變數",
        "之間", "間", "的", "正", "負", "與", "和", "相關性", "相關係數", "相關矩陣", "相關熱圖", "相關",
        "correlation matrix", "correlation", "all numeric columns",
    )
    pattern = "(?:" + "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True)) + r"|[\s，,。！？!?、/／+\-])+"
    return re.fullmatch(pattern, prompt, re.IGNORECASE) is not None


def _constrain_correlation_intent(intent: AnalysisIntent, prompt: str,
                                  profile: DatasetProfile) -> AnalysisIntent:
    """Prevent optional model-invented methods from becoming mandatory user requirements."""
    if _plain_correlation_request(prompt, profile):
        all_numeric = any(term in prompt.lower() for term in ("全部數值欄位", "所有數值欄位", "all numeric columns"))
        selected_names = default_correlation_columns(profile, include_identifiers=all_numeric)
        selected = [column for column in profile.columns if column.name in selected_names]
        requirement = AnalysisRequirement(id="q1", question="欄位相關矩陣", kind="correlation",
                                           measures=[column.name for column in selected])
        missing = [column.name for column in selected if column.missing]
        return AnalysisIntent(
            goal=_latest_request(prompt), requirements=[requirement],
            assumptions=["未指定相關方法，使用 Pearson 相關係數呈現正／負線性相關；不額外加入其他相關方法。",
                         "包含所有數值欄位（含數值類別與識別碼）；編碼間的相關性須謹慎解讀。"
                         if all_numeric
                         else "預設分析所有非識別碼的數值欄位，包含計數及數值類別，不因取值種類少而排除。"],
            data_limitations=[f"以下欄位有缺值：{', '.join(missing)}；各欄位配對只使用兩者皆有值的資料。"] if missing else [],
        )
    # Also guard against the opposite error: silently replacing a requested method with Pearson.
    explicit = _explicit_correlation_kind(prompt)
    if explicit:
        intent = intent.model_copy(deep=True)
        for req in intent.requirements:
            if req.kind in ("correlation", "pearson_correlation", "spearman_correlation", "kendall_correlation"):
                req.kind = explicit
    return intent


class CorrelationScope(BaseModel):
    columns: list[str] | None = None
    exclude_columns: list[str] = Field(default_factory=list)
    filters: list[FilterSpec] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


def _mentioned_columns(prompt: str, profile: DatasetProfile) -> list[str]:
    question = _latest_request(prompt)
    return [column.name for column in profile.columns if
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(column.name)}(?![A-Za-z0-9_])",
                      question, re.IGNORECASE)]


def _mentioned_numeric_columns(prompt: str, profile: DatasetProfile) -> list[str]:
    mentioned = set(_mentioned_columns(prompt, profile))
    return [column.name for column in profile.columns if column.dtype == "number" and column.name in mentioned]


def _needs_row_filter(prompt: str) -> bool:
    question = _latest_request(prompt).lower()
    return bool(re.search(r"女性|男性|female|male|(?<!\d)(?:19|20)\d{2}(?!\d)|[<>=]|大於|小於|以上|以下|之前|之後|期間|篩選|符合|僅限|限定", question))


def _mentioned_category_values(prompt: str, profile: DatasetProfile) -> list[tuple[str, str]]:
    question = _latest_request(prompt)
    matches = []
    for column in profile.columns:
        if column.dtype == "number":
            continue
        for value in column.sample:
            if len(value) < 2:
                continue
            boundary = rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])"
            if re.search(boundary, question, re.IGNORECASE):
                matches.append((column.name, value))
    return matches


def _validate_correlation_scope(prompt: str, profile: DatasetProfile, scope: CorrelationScope) -> None:
    question = _latest_request(prompt)
    for column, value in _mentioned_category_values(prompt, profile):
        if not any(filt.column == column and filt.value.lower() == value.lower() for filt in scope.filters):
            raise ValueError(f"相關矩陣未套用資料條件：{column}={value}")
    for word, accepted in (("女性", {"female", "女", "f"}), ("男性", {"male", "男", "m"})):
        if word in question and not any(filt.column.lower() in ("sex", "gender", "性別")
                                        and filt.value.lower() in accepted for filt in scope.filters):
            raise ValueError(f"相關矩陣未套用資料條件：{word}")
    for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question):
        if not any(year in filt.value for filt in scope.filters):
            raise ValueError(f"相關矩陣未套用年份條件：{year}")
    for column in profile.columns:
        pattern = rf"{re.escape(column.name)}\s*=\s*([^\s，,；;]+)"
        for value in re.findall(pattern, question, re.IGNORECASE):
            if not any(filt.column == column.name and filt.op == "eq" and
                       filt.value.lower() == value.lower() for filt in scope.filters):
                raise ValueError(f"相關矩陣未套用資料條件：{column.name}={value}")
    if (re.search(r"[<>]|大於|小於|以上|以下|之前|之後", question)
            and not any(filt.op in ("gt", "ge", "lt", "le") for filt in scope.filters)):
        raise ValueError("相關矩陣未套用範圍篩選條件")


def _demo_correlation_filters(prompt: str, profile: DatasetProfile) -> list[FilterSpec]:
    question = _latest_request(prompt)
    filters = []
    for column in profile.columns:
        for value in column.sample:
            if re.search(rf"{re.escape(column.name)}\s*=\s*{re.escape(value)}(?![A-Za-z0-9_])",
                         question, re.IGNORECASE):
                filters.append(FilterSpec(column=column.name, op="eq", value=value))
                break
    for words, values in ((("女性", "female"), {"female", "女", "f"}),
                          (("男性", "male"), {"male", "男", "m"})):
        if not any(word in question if not word.isascii() else
                   re.search(rf"\b{word}\b", question, re.IGNORECASE) for word in words):
            continue
        for column in profile.columns:
            if column.name.lower() not in ("sex", "gender", "性別"):
                continue
            match = next((value for value in column.sample if value.lower() in values), None)
            if match and not any(filt.column == column.name for filt in filters):
                filters.append(FilterSpec(column=column.name, op="eq", value=match))
                break
    return filters


def _extract_correlation_scope(prompt: str, profile: DatasetProfile) -> CorrelationScope:
    question = _latest_request(prompt)
    female = "女性" in question or bool(re.search(r"\bfemale\b", question, re.IGNORECASE))
    male = "男性" in question or bool(re.search(r"\bmale\b", question, re.IGNORECASE))
    if (female and male) or "男女" in question or "各性別" in question:
        raise ValueError("同時比較不同性別的相關矩陣尚未支援；請分別提出需求")
    mentioned = _mentioned_numeric_columns(prompt, profile)
    mentioned_names = set(_mentioned_columns(prompt, profile))
    nonnumeric = [column.name for column in profile.columns
                  if column.name in mentioned_names and column.dtype != "number"]
    if nonnumeric and not _needs_row_filter(prompt):
        raise ValueError(f"Pearson 相關矩陣只接受數值欄位：{', '.join(nonnumeric)}")
    if (not mentioned and not _needs_row_filter(prompt) and "排除" not in prompt
            and not _mentioned_category_values(prompt, profile)):
        return CorrelationScope()
    if DEMO_MODE:
        filters = _demo_correlation_filters(prompt, profile)
        if (_needs_row_filter(prompt) or _mentioned_category_values(prompt, profile)) and not filters:
            raise ValueError("示範模式無法安全解析相關矩陣的資料篩選；請啟用真實 Agent 模式")
        if "排除" in prompt:
            raise ValueError("示範模式無法安全解析要排除的相關矩陣欄位；請啟用真實 Agent 模式")
        scope = CorrelationScope(columns=mentioned or None, filters=filters)
        _validate_correlation_scope(prompt, profile, scope)
        return scope
    schema = [{"name": c.name, "type": c.dtype, "role": c.role, "sample": c.sample}
              for c in profile.columns]
    instruction = (
        "從相關矩陣需求擷取分析範圍。只把使用者指定要比較的數值欄位放入 columns；"
        "未指定欄位時 columns=null，會使用所有非識別碼的數值欄位（含計數與數值類別）；"
        "要排除的欄位放入 exclude_columns。"
        "資料列限制如『只看女性』或年份必須轉為 filters，值須使用欄位樣本中的實際編碼。"
        "不可把篩選欄位混入相關欄位。無法確定的限制放入 unresolved，不可忽略。"
        "只輸出符合結構的結果。"
    )
    model = _model().with_structured_output(CorrelationScope, method="function_calling", include_raw=True)
    with timer("llm_correlation_scope") as usage:
        response = model.invoke([("system", instruction), ("human", str({"question": _latest_request(prompt),
                                                                              "columns": schema}))])
        if response["parsing_error"]:
            raise ValueError("模型未能辨識相關矩陣的指定欄位與篩選條件") from response["parsing_error"]
        scope = response["parsed"]
        usage.update(response["raw"].usage_metadata or {})
    if scope.unresolved:
        raise ValueError(f"無法安全套用相關矩陣條件：{', '.join(scope.unresolved)}")
    if (len(mentioned) >= 2 and "排除" not in prompt
            and (not scope.columns or not set(mentioned).issubset(scope.columns))):
        raise ValueError("相關矩陣未完整辨識指定的數值欄位，請重新描述需求")
    if "排除" in prompt and not scope.exclude_columns:
        raise ValueError("相關矩陣未辨識要排除的欄位，請明確指定欄位")
    if _needs_row_filter(prompt) and not scope.filters:
        raise ValueError("相關矩陣未辨識資料篩選條件，請明確指定欄位與值")
    _validate_correlation_scope(prompt, profile, scope)
    return scope


def _correlation_requirement(prompt: str, profile: DatasetProfile) -> AnalysisRequirement:
    scope = _extract_correlation_scope(prompt, profile)
    all_numeric = any(term in _latest_request(prompt).lower() for term in
                      ("全部數值欄位", "所有數值欄位", "all numeric columns"))
    if all_numeric:
        selected = default_correlation_columns(profile, include_identifiers=True)
    else:
        selected = scope.columns or default_correlation_columns(profile)
    selected = [name for name in selected if name not in scope.exclude_columns]
    names = {column.name: column for column in profile.columns}
    if len(selected) < 2:
        raise ValueError("相關矩陣至少需要兩個數值欄位；請先在資料預覽中修正欄位型別")
    if len(selected) != len(set(selected)) or any(name not in names or names[name].dtype != "number" for name in selected):
        raise ValueError("相關矩陣指定的欄位必須是不重複的數值欄位")
    if any(name not in names for name in scope.exclude_columns):
        raise ValueError("相關矩陣排除清單包含不存在的欄位")
    if any(filt.column not in names for filt in scope.filters):
        raise ValueError("相關矩陣使用了不存在的篩選欄位")
    return AnalysisRequirement(id="q1", question="欄位相關矩陣",
                               kind=_explicit_correlation_kind(prompt) or "correlation",
                               measures=selected, filters=scope.filters)


def _correlation_plan(prompt: str, profile: DatasetProfile) -> AnalysisPlan:
    requirement = _correlation_requirement(prompt, profile)
    if requirement.kind != "correlation":
        raise ValueError(f"尚未提供「{requirement.kind}」分析工具")
    return AnalysisPlan(goal=_latest_request(prompt), dataset_version=profile.version,
                        steps=["依指定欄位與篩選條件選取資料", "兩兩計算 Pearson 相關係數"],
                        charts=[chart_for_requirement(requirement, "heatmap")])


def _candidate_chart_types(profile: DatasetProfile, spec: ChartSpec) -> list[str]:
    types = {c.name: c.dtype for c in profile.columns}
    if spec.aggregation != "none":
        return ["line", "bar", "pie"] if types.get(spec.x) == "date" else ["bar", "line", "pie"]
    if spec.y and types.get(spec.y) == "number":
        return ["scatter", "box", "line", "bar"]
    if types.get(spec.x) == "number":
        return ["histogram", "box", "bar"]
    return ["bar", "pie"]


def _jev_select(plan: AnalysisPlan, profile: DatasetProfile) -> AnalysisPlan:
    if not JEV_ENABLED or not os.getenv("TYPESAFE_API_KEY"):
        return plan
    try:
        from typesafe_sdk import Choice, TypeSafeClient

        with TypeSafeClient() as client:
            for spec in plan.charts:
                requirement = next((req for req in plan.intent.requirements if req.id == spec.requirement_id), None) if plan.intent else None
                if requirement and (requirement.requested_presentation or requirement.kind == "distribution"):
                    continue
                if spec.series or spec.chart_type in ("heatmap", "pivot"):
                    continue
                # An explicit chart request takes precedence over routing.
                if any(word in plan.goal.lower() for word in ("折線", "長條", "散點", "圓餅", "histogram", "line chart", "bar chart")):
                    continue
                candidates = _candidate_chart_types(profile, spec)
                if len(candidates) < 2:
                    continue
                with timer("jev_chart_choice") as usage:
                    response = client.system_one(
                        state={"goal": plan.goal, "x": spec.x, "y": spec.y,
                               "aggregation": spec.aggregation, "rationale": spec.rationale},
                        questions={"chart": Choice(instructions="Choose the chart that best communicates this analysis",
                                                   criteria={name: name for name in candidates})},
                    )
                    if response.usage:
                        usage.update(input_tokens=response.usage.input_tokens,
                                     output_tokens=response.usage.output_tokens)
                    answer = response.choices["chart"]
                    if answer.confidence < JEV_CONFIDENCE:
                        usage["fallback"] = True
                if answer.confidence >= JEV_CONFIDENCE and answer.choice in candidates:
                    spec.chart_type = answer.choice
    except Exception as exc:
        # Optional routing must not prevent the analysis.
        logger.warning("Jev chart routing failed; using planned chart: %s", exc)
    return plan


def _history(session_id: str) -> list[dict[str, str]]:
    runs = get_session(session_id)["runs"][-4:]
    return [{"question": r["prompt"], "answer": (r["result"] or {}).get("answer", "")[:600]}
            for r in runs if r["status"] == "completed"]


def _structured_call(schema: type[BaseModel], instruction: str, payload: dict, metric: str) -> BaseModel:
    model = _model().with_structured_output(schema, method="function_calling", include_raw=True)
    with timer(metric) as usage:
        response = model.invoke([("system", instruction), ("human", json.dumps(payload, ensure_ascii=False))])
        usage.update(response["raw"].usage_metadata or {})
        if response["parsing_error"] or response["parsed"] is None:
            raise InvalidProposal("模型輸出格式無效，請依結構重新產生方案")
        return schema.model_validate(response["parsed"])


class InvalidProposal(ValueError):
    pass


def _demo_intent(prompt: str, profile: DatasetProfile) -> AnalysisIntent:
    question = _latest_request(prompt)
    if _correlation_request(prompt):
        return AnalysisIntent(goal=question, requirements=[_correlation_requirement(prompt, profile)])
    mentioned = set(_mentioned_columns(prompt, profile))
    if "分布" in question or "distribution" in question.lower():
        candidates = [column for column in profile.columns
                      if (column.name in mentioned if mentioned else column.role != "identifier")
                      and column.unique > 0 and column.dtype != "date"]
        requirements = []
        for index, column in enumerate(candidates):
            numeric = column.dtype == "number" and column.role == "measure"
            requirements.append(AnalysisRequirement(
                id=f"dist_{index + 1}", question=f"{column.name} 的分布", kind="distribution",
                dimensions=[] if numeric else [column.name], measures=[column.name] if numeric else [],
                aggregation="none" if numeric else "count"))
        if requirements and not _needs_row_filter(prompt):
            return AnalysisIntent(goal=question, requirements=requirements, selection_mode="representative",
                                  assumptions=["示範模式優先選取數值與類別欄位，呈現分布概觀。"])
    dates = [c.name for c in profile.columns if c.dtype == "date"]
    dimensions = [c.name for c in profile.columns if c.name in mentioned
                  and (c.dtype != "number" or c.role == "category")]
    measures = [c.name for c in profile.columns if c.role == "measure"]
    chosen = [name for name in measures if name in mentioned] or measures[:1]
    if not dimensions:
        dimensions = dates[:1] or [c.name for c in profile.columns if c.dtype == "text"][:1]
    if dates and dates[0] in dimensions:
        dimensions = [dates[0], *[name for name in dimensions if name != dates[0]]]
    if _needs_row_filter(prompt):
        raise ValueError("示範模式無法完整解析資料篩選；請啟用真實 Agent 模式")
    lowered = question.lower()
    kind = "trend" if dimensions and dimensions[0] in dates else "comparison"
    aggregation = "sum" if chosen else "count"
    if any(word in lowered for word in ("平均", "mean", "average")):
        aggregation = "mean"
    elif any(word in lowered for word in ("中位", "median")):
        aggregation = "median"
    elif any(word in lowered for word in ("筆數", "件數", "人數", "count")):
        aggregation, chosen = "count", []
    if not dimensions and chosen:
        kind, aggregation = "distribution", "none"
    transform = "none"
    if any(word in lowered for word in ("成長", "growth", "月增")):
        transform = "growth"
    elif any(word in lowered for word in ("占比", "share")):
        transform = "share"
    elif any(word in lowered for word in ("死亡率", "存活率", "比例")):
        raise ValueError("示範模式無法完整解析比例分子；請啟用真實 Agent 模式")
    if any(word in lowered for word in ("預測", "forecast", "predict")):
        kind = "forecast"
    presentation = next((name for terms, name in (
        (("堆疊", "stacked"), "stacked_bar"), (("交叉表", "樞紐", "pivot"), "pivot"),
        (("長條", "bar chart"), "bar"), (("折線", "line chart"), "line"),
        (("圓餅", "pie"), "pie"), (("直方", "histogram"), "histogram"),
        (("箱形", "box"), "box"), (("散點", "scatter"), "scatter"))
        if any(term in lowered for term in terms)), None)
    req = AnalysisRequirement(id="q1", question=question, kind=kind, dimensions=dimensions,
                              measures=chosen, aggregation=aggregation, transform=transform,
                              date_grain="month" if dimensions and dimensions[0] in dates else None,
                              requested_presentation=presentation)
    return AnalysisIntent(goal=question, requirements=[req],
                          assumptions=["示範模式依欄位型別與明確關鍵字建立需求；複雜需求請啟用模型服務"])


def intent_node(state: AnalysisState) -> dict[str, Any]:
    frame, profile = get_dataset(state["dataset_id"])
    if DEMO_MODE:
        intent = _demo_intent(state["prompt"], profile)
    else:
        instruction = (
            "你是資料分析師。先根據使用者意圖與實際資料摘要，決定要回答哪些問題及需要哪些證據。"
            "這個階段不選繪圖工具、不產生圖表規格，也不要猜測後續工具的限制。使用繁體中文。"
            "先區分完整需求與開放探索：『有哪些值得注意的分布／趨勢／特徵』等未指定範圍的問題，"
            "selection_mode=representative，requirements 列出可供後續挑選的候選問題，不代表每項必須執行。"
            "使用者逐項指定欄位、要求全部或固定計算時 selection_mode=all，每項都必須完成。"
            "每項需求使用唯一 id；定義 question、分析目的 kind、dimensions、measures、aggregation、"
            "transform、filters、date_grain、top_n。kind 可用 comparison/trend/distribution/relationship/"
            "correlation，其他分析如 forecast/regression 請如實填寫，不可降級成歷史比較。"
            "dimensions 為分組維度，measures 為數值欄位；relationship 的兩個 measures 表示成對觀測。"
            "數值欄位自身的分布使用 distribution、measures=[欄位]、dimensions=[]、aggregation=none；"
            "按另一欄位分組才填 dimensions，不要將同一欄位同時放入 dimensions 和 measures。"
            "類別值分布使用 distribution、dimensions=[類別欄位]、measures=[]、aggregation=count，"
            "占比可用 transform=share；類別欄位不需要數值指標。缺值筆數已在資料摘要中，"
            "可以當成分布的限制說明，不必另立一項工具分析需求。"
            "不要為了方便呈現而更換指標、漏掉分組、篩選或問題。沒有要求排名時 top_n=null。"
            "時間趨勢把時間放在第一個 dimension；count 代表資料列筆數，measures=[]。"
            "growth 表示相鄰期間成長率；同比等不同方法請用不同名稱。"
            "條件比例使用 transform=rate、aggregation=count、measures=[]；rate_filter 記錄分子條件，"
            "filters 是共同母體限制。沒有轉換或彙總時用 none。未指定的合理假設列入 assumptions。"
            "requested_presentation 只記錄使用者明確指定的圖型（如 bar/line/pivot/stacked_bar），否則 null。"
            "相關矩陣未指定欄位時，選所有 dtype=number 且 role!=identifier 的欄位，"
            "包含數值類別、二元變數、序位編碼及計數；不能因 role=category 或取值種類少就排除。"
            "只有明確要求全部數值欄位或點名識別碼時才包括識別碼。文字與日期不自動編碼。"
            "requirements 只包含回答使用者原問題所必要的需求；不可把可選的延伸分析變成必要條件。"
            "一般『欄位之間的正/負相關性』是一項 correlation 需求，預設非識別碼的數值欄位與 Pearson，"
            "不可自行加上類別編碼的 Spearman、單調關係或其他方法作為第二項必要需求。"
            "只有使用者明確要求 Spearman 或單調關係時才使用 kind=spearman_correlation；"
            "明確指定的方法不可替換成 Pearson。"
            "保留缺少的必要欄位名稱並在 data_limitations 說明；不可捏造數據或在計算前宣告結論。"
            "修改紀錄按時間整合，後面的要求優先，保留未被修改的原始條件。"
        )
        intent = _structured_call(AnalysisIntent, instruction,
                                  {"question": state["prompt"], "data": data_summary(frame, profile),
                                   "recent_context": _history(state["session_id"])}, "llm_intent")
    intent = _constrain_correlation_intent(intent, state["prompt"], profile)
    intent = normalize_distribution_dimensions(intent)
    # Exploration may choose representative questions, but cannot drop explicit user scope.
    if ("修改紀錄" in state["prompt"] or _mentioned_columns(state["prompt"], profile) or _needs_row_filter(state["prompt"])
            or re.search(r"全部|所有|每個|分別|\b(?:all|each|every)\b", state["prompt"], re.IGNORECASE)):
        intent.selection_mode = "all"
    for requirement in intent.requirements:
        if requirement.kind == "correlation":
            intent.data_limitations.extend(correlation_scope_notes(profile, requirement.measures))
    intent.data_limitations = list(dict.fromkeys(intent.data_limitations))
    return {"intent": intent.model_dump(), "dataset_version": profile.version,
            "attempts": [], "fingerprints": [], "issues": []}


def _demo_proposal(intent: AnalysisIntent) -> ToolProposal:
    charts = []
    requirements = intent.requirements
    if intent.selection_mode == "representative":
        numeric = [req for req in requirements if req.measures]
        categories = [req for req in requirements if not req.measures]
        requirements = [*numeric[:1], *categories[:1], *numeric[1:], *categories[1:]][:3]
    for req in requirements:
        requested = presentation_name(req.requested_presentation)
        kind = requested or {"comparison": "bar", "trend": "line", "distribution":
                             "bar" if categorical_distribution(req) else "box" if req.dimensions else "histogram",
                             "relationship": "scatter",
                             "correlation": "heatmap"}[req.kind]
        chart = chart_for_requirement(req, "bar" if kind == "stacked_bar" else kind)
        chart.bar_mode = "stack" if kind == "stacked_bar" else "group"
        charts.append(chart)
    return ToolProposal(charts=charts, explanation="優先呈現數值分布與類別筆數，提供不同面向的概觀。"
                        if intent.selection_mode == "representative" else "")


def _tool_proposal(state: AnalysisState, intent: AnalysisIntent, profile: DatasetProfile) -> ToolProposal:
    if DEMO_MODE:
        return _demo_proposal(intent)
    instruction = (
        "根據已確定的分析需求，選擇相容的繪圖方式，輸出 ToolSelection。使用繁體中文。"
        "selection_mode=all 時每項需求恰好一張圖；representative 時依資料摘要選擇最有資訊的 1 至 3 項候選問題，"
        "兼顧不同資料型態與分布特徵，在 explanation 說明選擇原因。未選候選不代表沒有值得注意的現象。"
        "每張圖只填 requirement_id、chart_type、title、bar_mode、rationale。"
        "欄位、分組、篩選、統計方法、轉換、時間粒度與排名將由程式從需求直接組裝，禁止重新填寫這些參數。"
        "例如某類別只有三種值也不代表要加 top_n=3；需求未指定排名就不排名。"
        "可調整未指定的圖型；all 模式不可刪除需求，任何模式都不能更改選中需求的分析意義。"
        "工具能力由 catalog 決定；previous_attempts 的 issues 是實際驗證回饋。"
        "不要重複 previous_proposals 中已失敗的方案；利用回饋提出不同且等價的備案。"
        "沒有等價備案時回傳 charts=[]。不得聲稱新增或執行了未提供的工具。"
    )
    selection = _structured_call(ToolSelection, instruction,
                                {"intent": intent.model_dump(), "catalog": tool_catalog(),
                                 "data": data_summary(get_dataset(state["dataset_id"])[0], profile),
                                 "previous_attempts": state.get("attempts", []),
                                 "previous_proposals": state.get("fingerprints", [])}, "llm_tool_selection")
    proposal = compile_tool_selection(intent, selection, profile)
    if proposal.charts and not state.get("attempts"):
        routed = _jev_select(AnalysisPlan(goal=intent.goal, steps=[], charts=proposal.charts, intent=intent), profile)
        proposal.charts = routed.charts
    return proposal


def plan_node(state: AnalysisState) -> dict[str, Any]:
    _, profile = get_dataset(state["dataset_id"])
    if profile.version != state["dataset_version"]:
        raise ValueError("欄位型別已變更，請重新產生分析計畫")
    if len(state.get("attempts", [])) >= MAX_ATTEMPTS:
        raise ValueError("已達方案嘗試上限")
    intent = AnalysisIntent.model_validate(state["intent"])
    issues = intent_issues(intent, profile) if intent.selection_mode == "all" else []
    ids = [req.id for req in intent.requirements]
    if len(ids) != len(set(ids)):
        issues = [PlanningIssue(kind="invalid_plan", message="候選問題識別碼重複，無法可靠選擇方案")]
    blocked_by_intent = bool(issues)
    proposal = ToolProposal()
    if not issues:
        try:
            proposal = _tool_proposal(state, intent, profile)
        except ToolSelectionError as exc:
            issues = exc.issues
        except (InvalidProposal, ValidationError):
            issues = [PlanningIssue(kind="invalid_plan", message="模型輸出格式無效，請依結構重新產生完整方案")]
    return {"proposal": proposal.model_dump(), "issues": [issue.model_dump() for issue in issues],
            "blocked_by_intent": blocked_by_intent}


def validate_node(state: AnalysisState) -> dict[str, Any]:
    frame, profile = get_dataset(state["dataset_id"])
    if profile.version != state["dataset_version"]:
        raise ValueError("欄位型別已變更，請重新產生分析計畫")
    intent = AnalysisIntent.model_validate(state["intent"])
    proposal = ToolProposal.model_validate(state["proposal"])
    issues = [PlanningIssue.model_validate(item) for item in state["issues"]]
    fingerprints = list(state.get("fingerprints", []))
    if not issues:
        canonical = []
        for chart in sorted(proposal.charts, key=lambda item: item.requirement_id or ""):
            fields = chart.model_dump(exclude={"title", "rationale"})
            fields["filters"] = sorted(fields["filters"], key=lambda item: (item["column"], item["op"], item["value"]))
            if chart.chart_type != "bar" or not chart.series:
                fields.pop("bar_mode")
            canonical.append(fields)
        fingerprint = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        if not proposal.charts:
            issues = [PlanningIssue(kind="no_alternative", message="未找到保留原始需求的等價備案；尚不能據此判定缺少工具")]
        else:
            issues = proposal_issues(intent, proposal.charts, frame, profile)
            if not issues and intent.selection_mode == "representative" and not proposal.explanation.strip():
                issues = [PlanningIssue(kind="invalid_plan", message="探索方案必須說明選擇這些候選問題的原因")]
            if issues and fingerprint in fingerprints:
                issues = [*issues, PlanningIssue(kind="no_alternative", message="備案與先前失敗方案相同，且驗證問題仍未修正，已停止重複嘗試")]
            elif fingerprint not in fingerprints:
                fingerprints.append(fingerprint)
    attempt = PlanningAttempt(number=len(state.get("attempts", [])) + 1, issues=issues,
                              presentation=[chart.chart_type for chart in proposal.charts])
    attempts = [*state.get("attempts", []), attempt.model_dump()]
    output = {"attempts": attempts, "issues": [issue.model_dump() for issue in issues],
              "fingerprints": fingerprints}
    if not issues:
        selected_ids = {chart.requirement_id for chart in proposal.charts}
        selected_questions = [req.question for req in intent.requirements if req.id in selected_ids]
        if intent.selection_mode == "representative":
            omitted = [req.question for req in intent.requirements if req.id not in selected_ids]
            note = f"本次探索選取 {len(selected_ids)} 項候選問題：{proposal.explanation}"
            if omitted:
                note += " 尚未分析的候選問題：" + "、".join(omitted)
            intent.data_limitations.append(note)
        plan = AnalysisPlan(goal=intent.goal, dataset_version=state["dataset_version"], intent=intent,
                            steps=selected_questions, charts=proposal.charts,
                            attempts=[PlanningAttempt.model_validate(item) for item in attempts])
        output["plan"] = plan.model_dump()
    return output


def _planning_route(state: AnalysisState) -> str:
    if not state["issues"]:
        return "confirm"
    # Unavailable capabilities and missing/invalid data cannot be repaired by changing the plot.
    exploratory = state["intent"].get("selection_mode") == "representative"
    terminal = {"no_alternative"} if exploratory else {"missing_tool", "data", "no_alternative"}
    if (len(state["attempts"]) >= MAX_ATTEMPTS or DEMO_MODE or state.get("blocked_by_intent")
            or any(issue["kind"] in terminal for issue in state["issues"])):
        return "unavailable"
    return "plan"


def unavailable_node(state: AnalysisState) -> dict[str, Any]:
    labels = {"missing_tool": "工具能力不足", "data": "資料條件不足", "invalid_plan": "方案未通過驗證",
              "intent_mismatch": "方案偏離原始需求", "no_alternative": "沒有新的等價備案"}
    messages = list(dict.fromkeys(f"{labels[issue['kind']]}：{issue['message']}"
                                 for attempt in state["attempts"] for issue in attempt["issues"]))
    goal = AnalysisIntent.model_validate(state["intent"]).goal
    return {"failure": (f"無法完成「{goal}」：已檢查 {len(state['attempts'])} 輪方案（最多 {MAX_ATTEMPTS} 輪）。\n"
                        + "\n".join(messages)
                        + "\n在本次嘗試與現有能力下未找到可執行方案；未執行分析或改變原始需求。")}


def confirm_node(state: AnalysisState) -> dict[str, Any]:
    approved = interrupt({"kind": "confirm_plan", "plan": state["plan"]})
    return {"approved": bool(approved)}


def execute_node(state: AnalysisState) -> dict[str, Any]:
    frame, profile = get_dataset(state["dataset_id"])
    plan = upgrade_legacy_survival_rate(AnalysisPlan.model_validate(state["plan"]))
    if plan.dataset_version != profile.version:
        raise ValueError("欄位型別已變更，請重新產生分析計畫")
    if plan.intent:
        issues = proposal_issues(plan.intent, plan.charts, frame, profile)
        if issues:
            raise ValueError("已確認方案無法執行：" + "；".join(issue.message for issue in issues))
    charts, limitations = execute_plan(frame, plan, state["dataset_id"], profile)
    if plan.intent and plan.intent.selection_mode == "representative":
        limitations.extend(note for note in plan.intent.data_limitations if note.startswith("本次探索選取"))
    if DEMO_MODE:
        lines = [f"「{chart.title}」使用 {chart.summary['rows']} 筆圖表資料。"
                 for chart in charts]
        answer = "\n".join(lines) + "\n示範模式只顯示工具計算的數值，設定模型服務後可取得完整解釋。"
    else:
        evidence = [{"chart": c.title, "summary": c.summary, "table_sample": c.table[:8]} for c in charts]
        prompt = ("請以繁體中文回答原問題。僅根據提供的工具計算結果陳述數字；"
                  "指出最重要的趨勢與限制；不要將相關性說成因果，不要補造數據。"
                  "若為代表性探索，只描述已執行的候選問題並說明尚未涵蓋的範圍，不得聲稱已分析全部候選。"
                  f"\n問題：{state['prompt']}\n分析計畫：{plan.model_dump_json()}"
                  f"\n計算結果：{evidence}\n限制：{limitations}")
        with timer("llm_explain") as usage:
            response = _model().invoke(prompt)
            usage.update(response.usage_metadata or {})
            answer = response.content
        if not isinstance(answer, str):
            answer = str(answer)
    result = AnalysisResult(answer=answer, charts=charts, limitations=limitations, plan=plan)
    return {"result": result.model_dump()}


def _route(state: AnalysisState) -> str:
    return "execute" if state.get("approved") else END


builder = StateGraph(AnalysisState)
builder.add_node("intent", intent_node)
builder.add_node("plan", plan_node)
builder.add_node("validate", validate_node)
builder.add_node("unavailable", unavailable_node)
builder.add_node("confirm", confirm_node)
builder.add_node("execute", execute_node)
builder.add_edge(START, "intent")
builder.add_edge("intent", "plan")
builder.add_edge("plan", "validate")
builder.add_conditional_edges("validate", _planning_route,
                              {"plan": "plan", "confirm": "confirm", "unavailable": "unavailable"})
builder.add_edge("unavailable", END)
builder.add_conditional_edges("confirm", _route, {"execute": "execute", END: END})
builder.add_edge("execute", END)
_checkpoint_conn = sqlite3.connect(DATA_DIR / "checkpoints.sqlite3", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(_checkpoint_conn))


def start_run(run_id: str, session_id: str, dataset_id: str, prompt: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": run_id}}
    return graph.invoke({"session_id": session_id, "dataset_id": dataset_id, "prompt": prompt}, config)


def resume_run(run_id: str, approved: bool) -> dict[str, Any]:
    config = {"configurable": {"thread_id": run_id}}
    return graph.invoke(Command(resume=approved), config)
