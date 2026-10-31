from types import SimpleNamespace

import pandas as pd
import pytest

from backend import agent
from backend.analysis import execute_plan
from backend.models import (
    AnalysisIntent,
    AnalysisPlan,
    AnalysisRequirement,
    FilterSpec,
    ToolProposal,
)
from backend.planning import (
    chart_for_requirement,
    intent_issues,
    normalize_distribution_dimensions,
    proposal_issues,
)
from backend.storage import profile_frame
from tests.test_planning import run_with


@pytest.fixture
def exploration(monkeypatch):
    frame = pd.DataFrame({"Survived": [0, 1, 1, 0], "Pclass": [3, 1, 2, 3],
                          "Sex": ["female", "male", "female", "male"], "Age": [20, 30, None, 50],
                          "Fare": [10, 30, 20, 100], "Cabin": [None, "C1", None, None],
                          "Embarked": ["S", "C", "S", None]})
    profile = profile_frame(frame, "test", "test", None)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "JEV_ENABLED", False)
    requirements = []
    for index, column in enumerate(frame):
        numeric = column in ("Age", "Fare")
        # Reproduce the recorded intent, including numeric fields incorrectly grouping themselves.
        requirements.append(AnalysisRequirement(
            id=f"dist_{index + 1}", question=f"{column} 的分布", kind="distribution",
            dimensions=[column], measures=[column] if numeric else [],
            aggregation="none" if numeric else "count"))
    intent = AnalysisIntent(goal="找出值得注意的分布", selection_mode="representative", requirements=requirements)
    return frame, profile, intent


def selection(intent, indices, kinds, explanation="兼顧類別組成、年齡分布與票價長尾。"):
    normalized = normalize_distribution_dimensions(intent)
    charts = [chart_for_requirement(normalized.requirements[index], kind)
              for index, kind in zip(indices, kinds, strict=True)]
    return ToolProposal(charts=charts, explanation=explanation)


def legacy_test_recorded_seven_candidate_distribution_request_can_produce_three_charts(monkeypatch, exploration):
    frame, profile, intent = exploration
    selected = selection(intent, [2, 3, 4], ["bar", "histogram", "histogram"])
    state, model = run_with(monkeypatch, [intent, selected], "這份資料有哪些值得注意的分布？")
    assert state["__interrupt__"] and "failure" not in state
    assert len(state["intent"]["requirements"]) == 7
    assert state["intent"]["requirements"][3]["dimensions"] == []
    assert len(state["plan"]["charts"]) == 3
    assert len(state["attempts"]) == 1
    assert model.calls[1][2]["data"]["columns"][2]["top_values"]
    assert any("尚未分析" in note and "Cabin" in note for note in state["plan"]["intent"]["data_limitations"])
    plan = AnalysisPlan.model_validate(state["plan"])
    charts, notes = execute_plan(frame, plan, profile=profile)
    assert {row["Sex"]: row["count"] for row in charts[0].table} == {"female": 2, "male": 2}
    assert charts[1].summary["rows"] == 3
    assert any("排除 1 筆" in note for note in notes)


def legacy_test_exploration_retries_an_unavailable_candidate_with_a_supported_one(monkeypatch, exploration):
    _, _, intent = exploration
    intent.requirements.append(AnalysisRequirement(
        id="forecast", question="預測票價分布", kind="forecast", dimensions=["Age"],
        measures=["Fare"], aggregation="mean"))
    first = selection(intent, [7], ["line"])
    second = selection(intent, [2, 3], ["bar", "histogram"])
    state, model = run_with(monkeypatch, [intent, first, second], "這份資料有哪些值得注意的分布？")
    assert len(state["attempts"]) == 2 and state["__interrupt__"]
    assert state["attempts"][0]["issues"][0]["kind"] == "missing_tool"
    assert model.calls[2][2]["previous_attempts"][0]["issues"]
    assert all(chart["requirement_id"] != "forecast" for chart in state["plan"]["charts"])


def legacy_test_exploration_retries_invalid_plot_and_has_three_round_limit(monkeypatch, exploration):
    _, _, intent = exploration
    invalid = [selection(intent, [2], [kind]) for kind in ("histogram", "box", "scatter")]
    state, model = run_with(monkeypatch, [intent, *invalid], "這份資料有哪些值得注意的分布？")
    assert len(state["attempts"]) == 3 and len(model.calls) == 4
    assert "failure" in state and "plan" not in state
    assert "工具能力不足" not in state["failure"]


@pytest.mark.parametrize("prompt", ["查看所有欄位的分布", "比較 Age 與 Fare 的分布", "只看女性的分布"])
def legacy_test_explicit_scope_cannot_be_downgraded_to_representative(monkeypatch, exploration, prompt):
    _, _, intent = exploration
    state, model = run_with(monkeypatch, [intent], prompt)
    assert state["intent"]["selection_mode"] == "all"
    assert "failure" in state and "三張" in state["failure"]
    assert len(model.calls) == 1


def legacy_test_selection_explanation_is_required(monkeypatch, exploration):
    _, _, intent = exploration
    no_reason = selection(intent, [2], ["bar"], explanation="")
    fallback = selection(intent, [3], ["histogram"], explanation="優先查看年齡的分布及缺值影響。")
    state, _ = run_with(monkeypatch, [intent, no_reason, fallback], "這份資料有哪些值得注意的分布？")
    assert state["attempts"][0]["issues"][0]["kind"] == "invalid_plan"
    assert len(state["attempts"]) == 2 and state["__interrupt__"]


def test_exploratory_subset_cannot_change_selected_question_semantics(exploration):
    frame, profile, intent = exploration
    intent = normalize_distribution_dimensions(intent)
    intent.requirements[2].filters = [FilterSpec(column="Pclass", value="1")]
    candidate = selection(intent, [2], ["bar"])
    candidate.charts[0].filters = []
    assert proposal_issues(intent, candidate.charts, frame, profile)[0].kind == "intent_mismatch"


@pytest.mark.parametrize("transform, expected", [("none", {"female": 2, "male": 2}),
                                                 ("share", {"female": 50, "male": 50})])
def test_categorical_distribution_counts_and_shares(exploration, transform, expected):
    frame, profile, _ = exploration
    req = AnalysisRequirement(id="dist", question="Sex 分布", kind="distribution", dimensions=["Sex"],
                              aggregation="count", transform=transform)
    intent = AnalysisIntent(goal="分布", requirements=[req])
    assert not intent_issues(intent, profile)
    chart = chart_for_requirement(req, "bar")
    assert not proposal_issues(intent, [chart], frame, profile)
    charts, _ = execute_plan(frame, AnalysisPlan(goal="分布", steps=[], charts=[chart]), profile=profile)
    assert {row["Sex"]: row["count"] for row in charts[0].table} == expected


def test_demo_distribution_overview_uses_both_numeric_and_categorical_questions(monkeypatch, exploration):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    state, model = run_with(monkeypatch, [], "這份資料有哪些值得注意的分布？")
    assert state["__interrupt__"] and not model.calls
    assert len(state["plan"]["charts"]) == 3
    assert {chart["chart_type"] for chart in state["plan"]["charts"]} == {"bar", "histogram"}


def legacy_test_execution_keeps_exploration_scope_in_result_limitations(monkeypatch, exploration):
    _, _, intent = exploration
    state, _ = run_with(monkeypatch, [intent, selection(intent, [2], ["bar"])], "有哪些值得注意的分布？")
    monkeypatch.setattr(agent, "_model", lambda: SimpleNamespace(
        invoke=lambda _prompt: SimpleNamespace(content="類別分布概觀", usage_metadata={})))
    result = agent.execute_node(state)["result"]
    assert any("尚未分析" in note and "Age" in note for note in result["limitations"])
