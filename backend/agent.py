import logging
import os
import re
import sqlite3
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from backend.analysis import execute_plan
from backend.config import DATA_DIR, DEMO_MODE, JEV_CONFIDENCE, JEV_ENABLED, OPENAI_MODEL
from backend.metrics import timer
from backend.models import AnalysisPlan, AnalysisResult, ChartSpec, DatasetProfile, FilterSpec
from backend.plan_compat import upgrade_legacy_survival_rate
from backend.storage import get_dataset, get_session

logger = logging.getLogger(__name__)


class AnalysisState(TypedDict, total=False):
    dataset_id: str
    session_id: str
    prompt: str
    plan: dict[str, Any]
    approved: bool
    result: dict[str, Any]


def _model() -> ChatOpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("尚未設定 OPENAI_API_KEY；可啟用 DEMO_MODE 先體驗流程")
    base_url = os.getenv("OPENAI_BASE_URL")
    return ChatOpenAI(model=OPENAI_MODEL, base_url=base_url or None, timeout=35, max_retries=1)


def _demo_plan(prompt: str, profile: DatasetProfile) -> AnalysisPlan:
    multi = _demo_multi_dimension_plan(prompt, profile)
    if multi:
        return multi
    dates = [c.name for c in profile.columns if c.dtype == "date"]
    numerics = [c.name for c in profile.columns if c.dtype == "number"]
    categories = [c.name for c in profile.columns if c.dtype == "text"]
    x = dates[0] if dates else (categories[0] if categories else profile.columns[0].name)
    y = numerics[0] if numerics else None
    if dates and y:
        kind, agg, grain = "line", "sum", "month"
    elif categories and y:
        kind, agg, grain = "bar", "sum", None
    elif y:
        kind, agg, grain = "histogram", "none", None
        x = y
        y = None
    else:
        kind, agg, grain = "bar", "count", None
    chart = ChartSpec(title=f"{x} 分析", chart_type=kind, x=x, y=y,
                      aggregation=agg, date_grain=grain, top_n=20 if kind == "bar" else None,
                      rationale="示範模式依欄位型別選擇圖表")
    return AnalysisPlan(goal=prompt, dataset_version=profile.version,
                        steps=["檢查資料欄位與缺值", "依圖表設定彙總資料", "產生圖表並解釋數值"],
                        charts=[chart])


def _latest_request(prompt: str) -> str:
    if "修改紀錄（依時間順序" not in prompt:
        return prompt.strip()
    return re.sub(r"^\d+\.\s*", "", prompt.rsplit("\n", 1)[-1]).strip()


def _correlation_request(prompt: str) -> bool:
    # A revision's latest instruction takes precedence over the original request.
    latest = _latest_request(prompt).lower()
    return any(term in latest for term in (
        "相關性", "相關係數", "相關矩陣", "相關熱圖", "correlation", "正/負相關", "正負相關"))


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


def _demo_multi_dimension_plan(prompt: str, profile: DatasetProfile) -> AnalysisPlan | None:
    mentioned = set(_mentioned_columns(prompt, profile))
    dimensions = [column for column in profile.columns if column.name in mentioned and
                  (column.dtype in ("date", "text") or column.role == "category")]
    if len(dimensions) < 2:
        return None
    if _needs_row_filter(prompt):
        raise ValueError("雙維度需求含資料篩選；請啟用真實 Agent 模式並明確指定條件")
    dates = [column for column in dimensions if column.dtype == "date"]
    x = dates[0].name if dates else dimensions[0].name
    series = next(column.name for column in dimensions if column.name != x)
    measures = [column for column in profile.columns if column.role == "measure"]
    mentioned_measures = [column for column in measures if column.name in mentioned]
    y = mentioned_measures[0].name if mentioned_measures else None
    question = _latest_request(prompt).lower()
    if any(term in question for term in ("率", "比例", "占比", "成長", "growth", "share")):
        raise ValueError("雙維度比例或成長率尚未支援；請改用可彙總的數值或筆數")
    if any(term in question for term in ("平均", "mean", "average")):
        aggregation = "mean"
    elif any(term in question for term in ("中位", "median")):
        aggregation = "median"
    elif any(term in question for term in ("筆數", "件數", "人數", "count")):
        aggregation = "count"
        y = None
    else:
        aggregation = "sum" if y else "count"
    if aggregation in ("mean", "median") and not y:
        raise ValueError("平均與中位數需要明確的數值指標欄位")
    kind = "pivot" if any(term in question for term in ("交叉表", "樞紐", "pivot", "熱圖")) else (
        "line" if any(term in question for term in ("趨勢", "折線", "line")) else "bar")
    chart = ChartSpec(title=f"{x} × {series} 比較", chart_type=kind, x=x, series=series, y=y,
                      aggregation=aggregation,
                      bar_mode="stack" if "堆疊" in question else "group",
                      date_grain="month" if dates and "月" in question else None,
                      rationale="依明確提及的兩個分組欄位產生比較圖")
    return AnalysisPlan(goal=_latest_request(prompt), dataset_version=profile.version,
                        steps=["依兩個欄位分組", "彙總數值或筆數", "繪製分組比較圖"], charts=[chart])


def _explicit_multi_request(prompt: str) -> bool:
    question = _latest_request(prompt).lower()
    return ("分別" not in question and
            (question.count("各") >= 2 or any(term in question for term in
             ("交叉表", "樞紐", "堆疊", "多序列", "分組", "pivot", "stacked"))))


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
        "未指定欄位時 columns=null，會使用所有數值指標；要排除的欄位放入 exclude_columns。"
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


def _correlation_plan(prompt: str, profile: DatasetProfile) -> AnalysisPlan:
    scope = _extract_correlation_scope(prompt, profile)
    all_numeric = any(term in _latest_request(prompt).lower() for term in
                      ("全部數值欄位", "所有數值欄位", "all numeric columns"))
    if all_numeric:
        selected = [column.name for column in profile.columns if column.dtype == "number"]
    else:
        selected = scope.columns or [column.name for column in profile.columns if column.role == "measure"]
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
    chart = ChartSpec(title="欄位相關矩陣", chart_type="heatmap",
                      columns=selected, filters=scope.filters,
                      rationale=("對選定數值欄位兩兩計算 Pearson 相關係數；"
                                 + ("包含所有數值欄位" if all_numeric else
                                    "預設排除識別碼與數值類別" if scope.columns is None else "依指定欄位計算")))
    return AnalysisPlan(goal=_latest_request(prompt), dataset_version=profile.version,
                        steps=["依指定欄位與篩選條件選取資料", "兩兩計算 Pearson 相關係數",
                               "以單張熱圖比較正負相關性"],
                        charts=[chart])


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


def plan_node(state: AnalysisState) -> dict[str, Any]:
    _, profile = get_dataset(state["dataset_id"])
    if _correlation_request(state["prompt"]):
        plan = _correlation_plan(state["prompt"], profile)
    elif _explicit_multi_request(state["prompt"]) and not _needs_row_filter(state["prompt"]):
        plan = _demo_multi_dimension_plan(state["prompt"], profile)
        if plan is None:
            plan = _demo_plan(state["prompt"], profile) if DEMO_MODE else None
        if plan is None:
            plan = _llm_plan(state, profile)
    elif DEMO_MODE:
        plan = _demo_plan(state["prompt"], profile)
    else:
        plan = _llm_plan(state, profile)
    plan = upgrade_legacy_survival_rate(plan)
    plan.dataset_version = profile.version
    # Fail at planning time when any proposed field is absent.
    names = {c.name for c in profile.columns}
    for spec in plan.charts:
        if ((spec.chart_type != "heatmap" and spec.x not in names)
                or (spec.y and spec.y not in names)
                or (spec.series and spec.series not in names)
                or (spec.columns and any(column not in names for column in spec.columns))
                or (spec.rate_filter and spec.rate_filter.column not in names)):
            raise ValueError("分析計畫使用了不存在的欄位，請重新描述需求")
        if spec.chart_type == "heatmap" and (spec.x or spec.y or spec.series):
            raise ValueError("相關矩陣不使用 X/Y 欄位；雙維度熱圖請規劃 pivot")
        if spec.chart_type == "pivot" and not spec.series:
            raise ValueError("交叉表熱圖需要兩個分組欄位")
        if spec.series and (spec.series == spec.x or spec.chart_type not in ("bar", "line", "pivot")
                            or spec.aggregation == "none" or spec.transform != "none"):
            raise ValueError("雙維度分析計畫需要不同的分組欄位與可彙總的指標")
    if _explicit_multi_request(state["prompt"]):
        mentioned = set(_mentioned_columns(state["prompt"], profile))
        dimensions = [column.name for column in profile.columns if column.name in mentioned and
                      (column.dtype in ("date", "text") or column.role == "category")]
        if len(dimensions) > 2:
            raise ValueError("交叉比較目前最多支援兩個分組欄位")
        if len(dimensions) == 2 and not any({spec.x, spec.series} == set(dimensions) for spec in plan.charts):
            raise ValueError("分析計畫未完整納入兩個分組欄位，請重新描述需求")
        if len(dimensions) == 2 and _needs_row_filter(state["prompt"]) and any(
                not spec.filters for spec in plan.charts):
            raise ValueError("雙維度分析計畫未完整納入資料篩選條件，請明確指定欄位與值")
    return {"plan": plan.model_dump()}


def _llm_plan(state: AnalysisState, profile: DatasetProfile) -> AnalysisPlan:
    schema = [{"name": c.name, "type": c.dtype, "role": c.role, "missing": c.missing,
               "unique": c.unique, "sample": c.sample[:2]} for c in profile.columns]
    instruction = (
        "你是資料分析規劃員。用繁體中文回覆。只規劃單一資料表的探索分析。"
        "最多三張圖；圖表須能由提供的欄位計算。aggregation 為 sum/mean/count/median/none。"
        "日期趨勢使用 date_grain。transform 可選 none/share/growth/rate。"
        "使用 rate 時，aggregation=count、y=null、rate_filter 指定分子條件，"
        "對每個 x 群組計算符合條件筆數 / 該群組總筆數 * 100；rate 僅適合 bar 或 line。"
        "例如各 Sex 死亡率，x=Sex、rate_filter 為 Survived eq 0。"
        "若要求比較數值欄位間的相關性，規劃一張 heatmap：x=null、y=null、"
        "aggregation=none、transform=none；columns 可指定要比較的欄位，filters 為資料列條件。"
        "若以兩個分類欄位比較一個指標，x 為第一維、series 為第二維、y 為數值指標，"
        "使用 count/sum/mean/median 彙總，選 bar、line 或 pivot；堆疊長條使用 bar_mode=stack。"
        "雙維度比較不使用 share/growth/rate；不能省略使用者明確提及的第二分組欄位。"
        "goal 應是合併原始需求與修改後的簡短最終需求，不要複製修改紀錄。"
        "使用者已說明的指標或欄位定義視為確定，不要重複要求確認。"
        "若仍有歧義，採合理假設、在 steps 說明，clarification 僅作可選補充；"
        "不得以 clarification 阻止使用者執行。不得捏造欄位或數值。"
    )
    payload = {"question": state["prompt"], "columns": schema,
               "row_count": profile.rows, "recent_context": _history(state["session_id"])}
    model = _model().with_structured_output(AnalysisPlan, method="function_calling", include_raw=True)
    with timer("llm_plan") as usage:
        response = model.invoke([("system", instruction), ("human", str(payload))])
        if response["parsing_error"]:
            raise ValueError("模型未能產生有效的分析計畫") from response["parsing_error"]
        plan = response["parsed"]
        usage.update(response["raw"].usage_metadata or {})
    return _jev_select(plan, profile)


def confirm_node(state: AnalysisState) -> dict[str, Any]:
    approved = interrupt({"kind": "confirm_plan", "plan": state["plan"]})
    return {"approved": bool(approved)}


def execute_node(state: AnalysisState) -> dict[str, Any]:
    frame, profile = get_dataset(state["dataset_id"])
    plan = upgrade_legacy_survival_rate(AnalysisPlan.model_validate(state["plan"]))
    if plan.dataset_version != profile.version:
        raise ValueError("欄位型別已變更，請重新產生分析計畫")
    charts, limitations = execute_plan(frame, plan, state["dataset_id"], profile)
    if DEMO_MODE:
        lines = [f"「{chart.title}」使用 {chart.summary['rows']} 筆圖表資料。"
                 for chart in charts]
        answer = "\n".join(lines) + "\n示範模式只顯示工具計算的數值，設定模型服務後可取得完整解釋。"
    else:
        evidence = [{"chart": c.title, "summary": c.summary, "table_sample": c.table[:8]} for c in charts]
        prompt = ("請以繁體中文回答原問題。僅根據提供的工具計算結果陳述數字；"
                  "指出最重要的趨勢與限制；不要將相關性說成因果，不要補造數據。"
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
builder.add_node("plan", plan_node)
builder.add_node("confirm", confirm_node)
builder.add_node("execute", execute_node)
builder.add_edge(START, "plan")
builder.add_edge("plan", "confirm")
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
