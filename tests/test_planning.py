import json
import uuid
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent, analysis
from backend.app import app
from backend.models import (
    AnalysisIntent,
    AnalysisRequirement,
    FilterSpec,
    ToolProposal,
    ToolSelection,
)
from backend.planning import (
    chart_for_requirement,
    data_summary,
    intent_issues,
    normalize_cross_distributions,
    proposal_issues,
)
from backend.storage import profile_frame
from tests.test_app import wait_status


@pytest.fixture(autouse=True)
def legacy_planner(monkeypatch):
    """Retain regression coverage for persisted plans and the legacy opt-out."""
    monkeypatch.setattr(agent, "COMPOSABLE_TOOLS", False)


def comparison(**changes) -> AnalysisIntent:
    values = {"id": "q1", "question": "各類別營收加總", "kind": "comparison", "dimensions": ["category"],
              "measures": ["revenue"], "aggregation": "sum"}
    values.update(changes)
    return AnalysisIntent(goal="比較營收", requirements=[AnalysisRequirement(**values)])


def proposal(intent: AnalysisIntent, kind: str, **changes) -> ToolProposal:
    chart = chart_for_requirement(intent.requirements[0], kind).model_copy(update=changes)
    return ToolProposal(charts=[chart])


def test_legacy_intent_allows_text_date_for_runtime_conversion():
    frame = pd.DataFrame({"period": ["2025Q1", "2025Q2"], "revenue": [10, 20]})
    profile = profile_frame(frame, "test", "test", None)
    intent = comparison(dimensions=["period"], kind="trend", date_grain="quarter",
                        transform="growth")
    assert not intent_issues(intent, profile)


class ScriptedModel:
    """Exercise both structured model boundaries without network calls."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def with_structured_output(self, schema, **_kwargs):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls.append((self.schema, messages[0][1], json.loads(messages[1][1])))
        assert self.responses, "unexpected extra model call"
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if self.schema is ToolSelection and isinstance(response, ToolProposal):
            fields = {"requirement_id", "chart_type", "title", "bar_mode", "rationale"}
            response = ToolSelection(charts=[chart.model_dump(include=fields) for chart in response.charts],
                                     explanation=response.explanation)
        return {"parsed": response, "parsing_error": None if response else ValueError("invalid"),
                "raw": SimpleNamespace(usage_metadata={})}


@pytest.fixture
def dataset(monkeypatch):
    frame = pd.DataFrame({"category": ["A", "A", "B"], "product": ["X", "Y", "X"],
                          "revenue": [10, 20, 30], "date": pd.to_datetime(
                              ["2025-01-01", "2025-02-01", "2025-03-01"])})
    profile = profile_frame(frame, "test", "test", None)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "JEV_ENABLED", False)

    def forbid_execution(*_args, **_kwargs):
        pytest.fail("analysis must not execute before confirmation")

    monkeypatch.setattr(agent, "execute_plan", forbid_execution)
    monkeypatch.setattr(analysis, "render_chart", forbid_execution)
    return frame, profile


def run_with(monkeypatch, responses, prompt="比較各類別營收"):
    monkeypatch.setattr(agent, "COMPOSABLE_TOOLS", False)
    model = ScriptedModel(responses)
    monkeypatch.setattr(agent, "_model", lambda: model)
    run_id = uuid.uuid4().hex
    try:
        state = agent.start_run(run_id, "session", "test", prompt)
        return state, model
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def test_first_stage_sees_data_and_intent_only_then_tools(monkeypatch, dataset):
    intent = comparison()
    state, model = run_with(monkeypatch, [intent, proposal(intent, "bar")])
    assert [call[0] for call in model.calls] == [AnalysisIntent, ToolSelection]
    first = model.calls[0][2]
    assert "catalog" not in first and "chart_type" not in json.dumps(first)
    numeric = next(c for c in first["data"]["columns"] if c["name"] == "revenue")
    assert numeric["statistics"] == {"min": 10, "max": 30, "median": 20}
    assert "catalog" in model.calls[1][2]
    assert state["plan"]["intent"] == intent.model_dump()
    assert len(state["attempts"]) == 1
    assert state["__interrupt__"] and "result" not in state


@pytest.fixture
def correlation_dataset(monkeypatch, dataset):
    frame = pd.DataFrame({"PassengerId": [1, 2, 3], "Survived": [0, 1, 1], "Pclass": [3, 1, 2],
                          "Age": [20, 30, None], "SibSp": [0, 1, 2], "Parch": [0, 0, 1],
                          "Fare": [10, 30, 20], "Sex": ["female", "male", "female"]})
    profile = profile_frame(frame, "test", "test", None)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    return frame, profile


def test_plain_correlation_does_not_fail_on_model_added_spearman(monkeypatch, correlation_dataset):
    # Reproduce the reported failure: the model adds a mandatory second, unsupported analysis.
    expanded = AnalysisIntent(goal="找出欄位間正負相關", requirements=[
        AnalysisRequirement(id="R1", question="數值欄位相關性", kind="correlation",
                            measures=["Survived", "Age", "Fare"]),
        AnalysisRequirement(id="R2", question="類別編碼與數值之間的單調關係", kind="spearman_correlation",
                            measures=["Survived", "Pclass", "Age", "Fare"]),
    ], assumptions=["另以 Spearman 觀察單調關係"])
    expected = AnalysisIntent(goal="欄位之間的正/負相關性", requirements=[
        AnalysisRequirement(id="q1", question="欄位相關矩陣", kind="correlation",
                            measures=["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"])])
    state, model = run_with(monkeypatch, [expanded, proposal(expected, "heatmap")], "欄位之間的正/負相關性")
    assert "failure" not in state and state["__interrupt__"]
    assert state["plan"]["charts"][0]["columns"] == ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    assert len(state["intent"]["requirements"]) == 1
    assert "Pearson" in state["intent"]["assumptions"][0]
    assert "Age" in state["intent"]["data_limitations"][0]
    assert any("未納入識別碼" in note and "PassengerId" in note for note in state["intent"]["data_limitations"])
    assert any("非數值" in note and "Sex" in note for note in state["intent"]["data_limitations"])
    assert any("編碼" in note and "Pclass" in note for note in state["intent"]["data_limitations"])
    assert all("Spearman" not in assumption for assumption in state["intent"]["assumptions"])
    assert model.calls[1][2]["intent"] == state["intent"]
    assert len(model.calls) == 2 and len(state["attempts"]) == 1


@pytest.mark.parametrize("prompt", ["欄位之間的正/負相關性", "請問欄位間的正負相關性？", "Correlation Matrix"])
def test_unqualified_correlation_includes_numeric_categories_and_counts(correlation_dataset, prompt):
    _, profile = correlation_dataset
    result = agent._constrain_correlation_intent(comparison(), prompt, profile)
    assert result.requirements[0].kind == "correlation"
    assert result.requirements[0].measures == ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]


def test_explicit_all_numeric_scope_is_preserved(correlation_dataset):
    _, profile = correlation_dataset
    result = agent._constrain_correlation_intent(comparison(), "全部數值欄位的相關性", profile)
    assert result.requirements[0].measures == ["PassengerId", "Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]


@pytest.mark.parametrize("prompt", [
    "只看女性的 Age 與 Fare 相關性", "排除 PassengerId 的相關性", "分別比較各性別的相關性",
    "比較相關性和營收分布", "控制年齡後的相關性", "不要計算相關性",
    "原始需求：只看女性\n修改紀錄（依時間順序，後面的要求優先）：\n1. 改成欄位相關矩陣",
])
def test_scoped_complex_or_revised_requests_are_not_replaced(correlation_dataset, prompt):
    _, profile = correlation_dataset
    intent = AnalysisIntent(goal=prompt, requirements=[AnalysisRequirement(
        id="scope", question=prompt, kind="correlation", measures=["Age", "Fare"],
        filters=[FilterSpec(column="Pclass", value="1")])])
    assert agent._constrain_correlation_intent(intent, prompt, profile) == intent


@pytest.mark.parametrize("prompt", ["用 Spearman 分析欄位相關性", "分析欄位的單調關係"])
def test_explicit_spearman_is_not_silently_replaced_by_pearson(monkeypatch, correlation_dataset, prompt):
    intent = AnalysisIntent(goal=prompt, requirements=[AnalysisRequirement(
        id="q1", question=prompt, kind="correlation", measures=["Age", "Fare"])])
    state, model = run_with(monkeypatch, [intent], prompt)
    assert "spearman_correlation" in state["failure"]
    assert state["intent"]["requirements"][0]["kind"] == "spearman_correlation"
    assert len(model.calls) == 1 and "plan" not in state


def test_negated_method_is_not_imposed(correlation_dataset):
    _, profile = correlation_dataset
    intent = AnalysisIntent(goal="不要使用 Spearman", requirements=[AnalysisRequirement(
        id="q1", question="線性相關性", kind="correlation", measures=["Age", "Fare"])])
    assert agent._constrain_correlation_intent(intent, "不要使用 Spearman", profile) == intent


def test_demo_explicit_method_also_reports_actual_capability(monkeypatch, correlation_dataset):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    state, model = run_with(monkeypatch, [], "用 Spearman 分析欄位相關性")
    assert "spearman_correlation" in state["failure"]
    assert not model.calls


def test_invalid_plot_retries_with_feedback_and_preserves_intent(monkeypatch, dataset):
    intent = comparison(dimensions=["category", "product"])
    state, model = run_with(monkeypatch, [intent, proposal(intent, "pie"), proposal(intent, "bar")])
    assert len(state["attempts"]) == 2
    assert state["attempts"][0]["issues"][0]["kind"] == "invalid_plan"
    assert model.calls[2][2]["previous_attempts"][0]["issues"]
    assert model.calls[2][2]["previous_proposals"]
    assert model.calls[1][2]["intent"] == model.calls[2][2]["intent"]
    assert state["plan"]["charts"][0]["series"] == "product"
    assert "result" not in state


def test_third_attempt_can_succeed(monkeypatch, dataset):
    intent = comparison()
    state, model = run_with(monkeypatch, [intent, proposal(intent, "scatter"),
                                         proposal(intent, "histogram"), proposal(intent, "bar")])
    assert len(model.calls) == 4  # One intent call, three complete candidate plans.
    assert len(state["attempts"]) == 3
    assert state["plan"]["charts"][0]["aggregation"] == "sum"


def test_three_failed_candidates_stop_without_claiming_missing_tools(monkeypatch, dataset):
    intent = comparison()
    state, model = run_with(monkeypatch, [intent, proposal(intent, "scatter"),
                                         proposal(intent, "histogram"), proposal(intent, "box")])
    assert len(model.calls) == 4
    assert len(state["attempts"]) == 3
    assert "3 輪" in state["failure"]
    assert "工具能力不足" not in state["failure"]
    assert "plan" not in state and "result" not in state and "__interrupt__" not in state


def test_repeated_plan_stops_early_even_if_title_changes(monkeypatch, dataset):
    intent = comparison()
    state, model = run_with(monkeypatch, [intent, proposal(intent, "scatter"),
                                         proposal(intent, "scatter", title="新標題", rationale="新說法")])
    assert len(model.calls) == 3
    assert len(state["attempts"]) == 2
    assert "相同" in state["failure"]


@pytest.mark.parametrize("changes, expected", [
    ({"kind": "forecast"}, "forecast"),
    ({"aggregation": "std"}, "std"),
    ({"dimensions": ["date", "category"], "transform": "growth"}, "雙維度"),
    ({"requested_presentation": "sankey"}, "sankey"),
])
def test_verified_missing_capability_stops_without_futile_retries(monkeypatch, dataset, changes, expected):
    state, model = run_with(monkeypatch, [comparison(**changes)])
    assert len(model.calls) == 1
    assert len(state["attempts"]) == 1
    assert "工具能力不足" in state["failure"] and expected in state["failure"]
    assert "plan" not in state


def test_empty_filtered_dataset_is_data_problem_not_missing_tool(monkeypatch, dataset):
    intent = comparison(filters=[FilterSpec(column="category", value="missing")])
    state, model = run_with(monkeypatch, [intent, proposal(intent, "bar")])
    assert len(model.calls) == 2
    assert "篩選後沒有可分析的資料" in state["failure"]
    assert "資料條件不足" in state["failure"] and "工具能力不足" not in state["failure"]


def test_missing_column_is_reported_before_tool_selection(monkeypatch, dataset):
    state, model = run_with(monkeypatch, [comparison(measures=["profit"])])
    assert len(model.calls) == 1
    assert "資料缺少欄位：profit" in state["failure"]
    assert "工具能力不足" not in state["failure"]


def test_model_declining_does_not_establish_tool_gap(monkeypatch, dataset):
    state, _ = run_with(monkeypatch, [comparison(), ToolProposal(explanation="缺少所有工具")])
    assert "尚不能據此判定缺少工具" in state["failure"]
    assert "工具能力不足" not in state["failure"]


def test_malformed_proposals_count_toward_budget(monkeypatch, dataset):
    state, model = run_with(monkeypatch, [comparison(), None, None, None])
    assert len(model.calls) == 4
    assert len(state["attempts"]) == 3
    assert "模型輸出格式無效" in state["failure"]


def test_service_failure_is_not_retried_as_tool_gap(monkeypatch, dataset):
    with pytest.raises(TimeoutError, match="service unavailable"):
        run_with(monkeypatch, [comparison(), TimeoutError("service unavailable")])


@pytest.mark.parametrize("changes", [
    {"aggregation": "mean"}, {"filters": []}, {"transform": "share"}, {"top_n": 1},
    {"series": "product"}, {"y": "category"},
])
def test_fallback_cannot_change_computation_or_scope(dataset, changes):
    frame, profile = dataset
    intent = comparison(filters=[FilterSpec(column="category", value="A")])
    candidate = proposal(intent, "bar", **changes)
    issues = proposal_issues(intent, candidate.charts, frame, profile)
    assert issues and issues[0].kind == "intent_mismatch"


def test_fallback_cannot_drop_or_duplicate_question(dataset):
    frame, profile = dataset
    intent = comparison()
    intent.requirements.append(intent.requirements[0].model_copy(update={"id": "q2"}))
    one = proposal(intent, "bar").charts
    assert proposal_issues(intent, one, frame, profile)[0].kind == "intent_mismatch"
    assert proposal_issues(intent, one * 2, frame, profile)[0].kind == "intent_mismatch"


def test_explicit_chart_request_is_preserved(dataset):
    frame, profile = dataset
    intent = comparison(requested_presentation="bar")
    assert proposal_issues(intent, proposal(intent, "line").charts, frame, profile)[0].kind == "intent_mismatch"


def test_distribution_is_not_replaced_with_average(dataset):
    frame, profile = dataset
    intent = comparison(kind="distribution", dimensions=[], aggregation="none")
    assert not intent_issues(intent, profile)
    assert not proposal_issues(intent, proposal(intent, "histogram").charts, frame, profile)
    assert proposal_issues(intent, proposal(intent, "bar").charts, frame, profile)[0].kind == "invalid_plan"


def test_cross_distribution_normalizes_category_pairs_and_wide_binary_indicators():
    frame = pd.DataFrame({
        "Type": ["L", "L", "M", "M", "M"],
        "Machine failure": [0, 1, 0, 1, 1],
        "TWF": [1, 0, 1, 0, 1],
        "HDF": [0, 1, 0, 1, 1],
        "PWF": [0, 0, 1, 0, 0],
    })
    profile = profile_frame(frame, "cross", "cross", None)
    intent = AnalysisIntent(goal="產品型號與缺陷類型的交叉分布", requirements=[
        AnalysisRequirement(id="status", question="Type 與 Machine failure 的交叉分布",
                            kind="distribution", dimensions=["Type", "Machine failure"],
                            aggregation="count"),
        AnalysisRequirement(id="defects", question="Type 下各缺陷類型的交叉分布",
                            kind="distribution", dimensions=["Type", "TWF", "HDF", "PWF"],
                            aggregation="count"),
    ])
    normalized = normalize_cross_distributions(intent, profile)
    status, defects = normalized.requirements
    assert status.kind == "comparison" and status.dimensions == ["Type", "Machine failure"]
    assert defects.kind == "indicator_distribution"
    assert defects.dimensions == ["Type"] and defects.measures == ["TWF", "HDF", "PWF"]
    assert defects.aggregation == "sum"
    assert not intent_issues(normalized, profile)


def test_recorded_product_defect_cross_distribution_reaches_confirmation(monkeypatch):
    frame = pd.DataFrame({
        "Type": ["L", "L", "M", "M"], "Machine failure": [0, 1, 0, 1],
        "TWF": [0, 1, 1, 0], "HDF": [0, 0, 1, 1], "PWF": [0, 0, 0, 1],
        "OSF": [0, 1, 0, 0], "RNF": [0, 0, 0, 0],
    })
    profile = profile_frame(frame, "test", "test", None)
    raw = AnalysisIntent(goal="分析產品型號與缺陷類型的交叉分布", requirements=[
        AnalysisRequirement(id="req_1", question="產品型號與整體缺陷狀態的交叉分布",
                            kind="distribution", dimensions=["Type", "Machine failure"],
                            aggregation="count"),
        AnalysisRequirement(id="req_2", question="產品型號下各缺陷類型的交叉分布",
                            kind="distribution",
                            dimensions=["Type", "TWF", "HDF", "PWF", "OSF", "RNF"],
                            aggregation="count"),
    ])
    selection = ToolSelection(charts=[
        {"requirement_id": "req_1", "chart_type": "bar"},
        {"requirement_id": "req_2", "chart_type": "bar"},
    ])
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    state, _ = run_with(monkeypatch, [raw, selection], "產品型號與缺陷類型的交叉分布")
    assert "failure" not in state and state["__interrupt__"]
    charts = state["plan"]["charts"]
    assert charts[0]["x"] == "Type" and charts[0]["series"] == "Machine failure"
    assert charts[1]["reshape"] == "binary_indicators"
    assert charts[1]["columns"] == ["TWF", "HDF", "PWF", "OSF", "RNF"]


@pytest.mark.parametrize("dimensions", [
    ["Type", "TWF", "HDF", "PWF", "OSF", "RNF"],
    ["Type", "缺陷類型"],
])
def test_comparison_cross_distribution_recovers_wide_binary_indicators(dimensions):
    frame = pd.DataFrame({
        "Type": ["L", "M"], "TWF": [0, 1], "HDF": [1, 0], "PWF": [0, 1],
        "OSF": [0, 1], "RNF": [0, 0],
    })
    profile = profile_frame(frame, "test", "test", None)
    intent = AnalysisIntent(
        goal="產品型號與缺陷類型的交叉分布",
        requirements=[AnalysisRequirement(
            id="req_1", question="Type 與各缺陷類型指標（TWF、HDF、PWF、OSF、RNF）的交叉分布",
            kind="comparison", dimensions=dimensions, aggregation="count")],
        assumptions=["五個缺陷欄位皆為二元指標。"],
    )
    normalized = normalize_cross_distributions(intent, profile)
    requirement = normalized.requirements[0]
    assert requirement.kind == "indicator_distribution"
    assert requirement.dimensions == ["Type"]
    assert requirement.measures == ["TWF", "HDF", "PWF", "OSF", "RNF"]
    assert not intent_issues(normalized, profile)


def test_data_summary_is_json_safe_for_infinity_and_dates(dataset):
    frame, profile = dataset
    frame["revenue"] = frame["revenue"].astype(float)
    frame.loc[0, "revenue"] = float("inf")
    summary = data_summary(frame, profile)
    json.dumps(summary, allow_nan=False)
    date = next(item for item in summary["columns"] if item["name"] == "date")
    assert date["range"] == ["2025-01-01 00:00:00", "2025-03-01 00:00:00"]
    category = next(item for item in summary["columns"] if item["name"] == "category")
    assert category["non_null_count"] == 3
    assert category["non_null_unique"] is False
    assert category["duplicate_non_null_count"] == 1


def test_confirmation_resumes_validated_fallback_and_executes_once(monkeypatch):
    frame = pd.DataFrame({"category": ["A", "A", "B"], "revenue": [10, 20, 40]})
    profile = profile_frame(frame, "confirm", "confirm", None)
    intent = comparison()
    model = ScriptedModel([intent, proposal(intent, "histogram"), proposal(intent, "bar")])
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "JEV_ENABLED", False)
    monkeypatch.setattr(agent, "_model", lambda: model)
    executions = []

    def execute(*args):
        executions.append(args[1])
        return [], []

    monkeypatch.setattr(agent, "execute_plan", execute)
    run_id = uuid.uuid4().hex
    try:
        state = agent.start_run(run_id, "session", "confirm", "比較各類別營收")
        assert len(state["attempts"]) == 2
        assert not executions
        monkeypatch.setattr(agent, "_model", lambda: SimpleNamespace(
            invoke=lambda _prompt: SimpleNamespace(content="分析完成", usage_metadata={})))
        result = agent.resume_run(run_id, True)
        assert len(executions) == 1
        assert executions[0].intent == intent
        assert executions[0].charts[0].aggregation == "sum"
        assert result["result"]["answer"] == "分析完成"
        assert len(result["result"]["plan"]["attempts"]) == 2
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def test_cancelled_plan_never_executes(monkeypatch, dataset):
    intent = comparison()
    model = ScriptedModel([intent, proposal(intent, "bar")])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run_id = uuid.uuid4().hex
    try:
        agent.start_run(run_id, "session", "test", "比較各類別營收")
        state = agent.resume_run(run_id, False)
        assert not state["approved"] and "result" not in state
        assert len(model.calls) == 2
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def test_failed_planning_is_persisted_and_cannot_be_confirmed(monkeypatch):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        dataset_id = client.post("/api/datasets", files={"file": (
            "forecast.csv", b"category,revenue\nA,10\nB,20\n", "text/csv")}).json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id, "text": "預測營收"}).json()["id"]
            run = wait_status(client, run_id, "failed")
            assert run["status"] == "failed"
            assert "forecast" in run["error"]
            assert run["planning_report"]["intent"]["requirements"][0]["kind"] == "forecast"
            assert len(run["planning_report"]["attempts"]) == 1
            assert run["plan"] is None and run["result"] is None
            assert client.post(f"/api/runs/{run_id}/confirm", json={"approved": True}).status_code == 409
            persisted = client.get(f"/api/sessions/{session_id}").json()["runs"][0]
            assert persisted["planning_report"] == run["planning_report"]
        finally:
            client.delete(f"/api/datasets/{dataset_id}")
