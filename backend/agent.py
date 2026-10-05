import logging
import os
import sqlite3
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from backend.analysis import execute_plan
from backend.config import DATA_DIR, DEMO_MODE, JEV_CONFIDENCE, JEV_ENABLED, OPENAI_MODEL
from backend.metrics import timer
from backend.models import AnalysisPlan, AnalysisResult, ChartSpec, DatasetProfile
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
    if DEMO_MODE:
        plan = _demo_plan(state["prompt"], profile)
    else:
        schema = [{"name": c.name, "type": c.dtype, "missing": c.missing,
                   "unique": c.unique, "sample": c.sample[:2]} for c in profile.columns]
        instruction = (
            "你是資料分析規劃員。用繁體中文回覆。只規劃單一資料表的探索分析。"
            "最多三張圖；圖表須能由提供的欄位計算。aggregation 為 sum/mean/count/median/none。"
            "日期趨勢使用 date_grain。transform 可選 none/share/growth/rate。"
            "使用 rate 時，aggregation=count、y=null、rate_filter 指定分子條件，"
            "對每個 x 群組計算符合條件筆數 / 該群組總筆數 * 100；rate 僅適合 bar 或 line。"
            "例如各 Sex 死亡率，x=Sex、rate_filter 為 Survived eq 0。"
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
        plan = _jev_select(plan, profile)
    plan = upgrade_legacy_survival_rate(plan)
    plan.dataset_version = profile.version
    # Fail at planning time when any proposed field is absent.
    names = {c.name for c in profile.columns}
    for spec in plan.charts:
        if (spec.x not in names or (spec.y and spec.y not in names)
                or (spec.rate_filter and spec.rate_filter.column not in names)):
            raise ValueError("分析計畫使用了不存在的欄位，請重新描述需求")
    return {"plan": plan.model_dump()}


def confirm_node(state: AnalysisState) -> dict[str, Any]:
    approved = interrupt({"kind": "confirm_plan", "plan": state["plan"]})
    return {"approved": bool(approved)}


def execute_node(state: AnalysisState) -> dict[str, Any]:
    frame, profile = get_dataset(state["dataset_id"])
    plan = upgrade_legacy_survival_rate(AnalysisPlan.model_validate(state["plan"]))
    if plan.dataset_version != profile.version:
        raise ValueError("欄位型別已變更，請重新產生分析計畫")
    charts, limitations = execute_plan(frame, plan, state["dataset_id"])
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
