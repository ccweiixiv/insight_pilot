import pandas as pd
import pytest
from pydantic import ValidationError

from backend import agent
from backend.analysis import execute_plan
from backend.models import (
    AnalysisIntent,
    AnalysisPlan,
    AnalysisRequirement,
    ChartChoice,
    FilterSpec,
    ToolSelection,
)
from backend.planning import compile_tool_selection, proposal_issues
from backend.storage import profile_frame
from tests.test_planning import run_with


@pytest.fixture
def recorded_case(monkeypatch):
    frame = pd.DataFrame({"Survived": [0, 1, 1, 0], "Pclass": [3, 1, 2, 3],
                          "Sex": ["female", "male", "female", "male"]})
    profile = profile_frame(frame, "test", "test", None)
    intent = AnalysisIntent(goal="值得注意的分布", selection_mode="representative", requirements=[
        AnalysisRequirement(id=f"dist_{name.lower()}", question=f"{name} 的分布", kind="distribution",
                            dimensions=[name], aggregation="count", transform="share")
        for name in frame])
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "JEV_ENABLED", False)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    return frame, profile, intent


def legacy_test_reported_pie_and_category_share_case_compiles_without_model_rewriting_parameters(monkeypatch, recorded_case):
    frame, profile, intent = recorded_case
    selection = ToolSelection(charts=[
        ChartChoice(requirement_id="dist_survived", chart_type="pie"),
        ChartChoice(requirement_id="dist_pclass", chart_type="bar"),
        ChartChoice(requirement_id="dist_sex", chart_type="bar"),
    ], explanation="呈現生存、艙等及性別結構。")
    state, model = run_with(monkeypatch, [intent, selection], "這份資料有哪些值得注意的分布？")
    assert state["__interrupt__"] and "failure" not in state
    assert len(state["attempts"]) == 1
    assert model.calls[1][0] is ToolSelection
    plan = AnalysisPlan.model_validate(state["plan"])
    assert [chart.x for chart in plan.charts] == ["Survived", "Pclass", "Sex"]
    assert all(chart.columns is None and chart.y is None and chart.top_n is None for chart in plan.charts)
    assert all(chart.aggregation == "count" and chart.transform == "share" for chart in plan.charts)
    charts, _ = execute_plan(frame, plan, profile=profile)
    assert {row["Pclass"]: row["count"] for row in charts[1].table} == {1: 25, 2: 25, 3: 50}
    assert sum(row["count"] for row in charts[0].table) == pytest.approx(100)


@pytest.mark.parametrize("field,value", [("x", "Sex"), ("columns", ["Survived"]),
                                        ("top_n", 3), ("transform", "none"), ("filters", [])])
def test_model_selection_schema_does_not_allow_rewriting_analysis_parameters(field, value):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChartChoice.model_validate({"requirement_id": "dist", "chart_type": "bar", field: value})


def test_compiler_preserves_explicit_filter_and_ranking(recorded_case):
    frame, profile, _ = recorded_case
    req = AnalysisRequirement(id="dist", question="女性艙等占比前兩名", kind="distribution",
                              dimensions=["Pclass"], aggregation="count", transform="share", top_n=2,
                              filters=[FilterSpec(column="Sex", value="female")])
    intent = AnalysisIntent(goal=req.question, requirements=[req])
    selection = ToolSelection(charts=[ChartChoice(requirement_id="dist", chart_type="bar")])
    proposal = compile_tool_selection(intent, selection, profile)
    chart = proposal.charts[0]
    assert chart.filters == req.filters and chart.top_n == 2 and chart.transform == "share"
    assert not proposal_issues(intent, proposal.charts, frame, profile)
    result, _ = execute_plan(frame, AnalysisPlan(goal=req.question, steps=[], charts=proposal.charts), profile=profile)
    assert {row["Pclass"]: row["count"] for row in result[0].table} == {2: 50, 3: 50}


def legacy_test_unknown_selection_id_returns_actionable_feedback_and_can_retry(monkeypatch, recorded_case):
    _, _, intent = recorded_case
    bad = ToolSelection(charts=[ChartChoice(requirement_id="unknown", chart_type="bar")], explanation="示範")
    good = ToolSelection(charts=[ChartChoice(requirement_id="dist_sex", chart_type="bar")], explanation="選取性別分布")
    state, model = run_with(monkeypatch, [intent, bad, good], "這份資料有哪些值得注意的分布？")
    assert state["__interrupt__"] and len(state["attempts"]) == 2
    assert "unknown" in model.calls[2][2]["previous_attempts"][0]["issues"][0]["message"]


def legacy_test_same_charts_can_succeed_after_explanation_is_fixed(monkeypatch, recorded_case):
    _, _, intent = recorded_case
    first = ToolSelection(charts=[ChartChoice(requirement_id="dist_sex", chart_type="bar")])
    second = first.model_copy(update={"explanation": "以性別組成作為分布概觀的切入點。"})
    state, _ = run_with(monkeypatch, [intent, first, second], "這份資料有哪些值得注意的分布？")
    assert len(state["attempts"]) == 2 and state["__interrupt__"]


def test_legacy_mismatch_diagnostics_identify_exact_parameters(recorded_case):
    frame, profile, intent = recorded_case
    selection = ToolSelection(charts=[ChartChoice(requirement_id="dist_pclass", chart_type="bar")])
    proposal = compile_tool_selection(intent, selection, profile)
    proposal.charts[0].top_n = 3
    proposal.charts[0].x = None
    issues = proposal_issues(intent, proposal.charts, frame, profile)
    assert issues[0].kind == "intent_mismatch"
    assert "top_n 應為 None" in issues[0].message and "x 應為 'Pclass'" in issues[0].message
