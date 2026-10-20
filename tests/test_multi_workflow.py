import pandas as pd
import pytest

from backend import workflow
from backend.models import AgentReview, AnalysisIntent, AnalysisRequirement, ToolWorkflow


def test_join_different_names_null_keys_and_unmatched_counts():
    left = pd.DataFrame({"customer_id": [1, 1, 2, None, None], "amount": [10, 20, 40, 5, 6]})
    right = pd.DataFrame({"id": [1, None, 3], "region": ["North", "Unknown", "West"]})
    out, notes = workflow.apply_tool("join", [left, right], {
        "left_on": ["customer_id"], "right_on": ["id"], "how": "left"})
    assert len(out) == len(left)
    assert out["region"].tolist()[:2] == ["North", "North"]
    assert out["region"].isna().sum() == 3
    assert "左表未匹配 3 列；右表未匹配 2 列" in notes[0]
    inner, _ = workflow.apply_tool("join", [left, right], {
        "left_on": ["customer_id"], "right_on": ["id"], "how": "inner"})
    assert len(inner) == 2


def test_join_composite_keys_and_duplicates():
    left = pd.DataFrame({"a": [1, 1, None], "b": [2, 3, 3]})
    right = pd.DataFrame({"x": [1, 1, None], "y": [2, 4, 3], "value": [10, 20, 30]})
    out, _ = workflow.apply_tool("join", [left, right], {
        "left_on": ["a", "b"], "right_on": ["x", "y"], "cardinality": "one_to_one"})
    assert out["value"].iloc[0] == 10
    assert out["value"].isna().sum() == 2
    with pytest.raises(ValueError, match="唯一性"):
        workflow.apply_tool("join", [left, pd.concat([right, right])], {
            "left_on": ["a", "b"], "right_on": ["x", "y"]})
    with pytest.raises(ValueError, match="唯一性"):
        workflow.apply_tool("join", [pd.concat([left, left]), right], {
            "left_on": ["a", "b"], "right_on": ["x", "y"], "cardinality": "one_to_one"})
    with pytest.raises(ValueError, match="同名非鍵"):
        workflow.apply_tool("join", [left.assign(value=3), right], {"left_on": ["a", "b"], "right_on": ["x", "y"]})


@pytest.mark.parametrize("parameters", [
    {}, {"on": ["a"], "left_on": ["b"]}, {"left_on": ["a"], "right_on": ["b", "c"]},
    {"on": ["a", "a"]}, {"on": ["a"], "cardinality": "many_to_many"},
])
def test_invalid_join_parameters(parameters):
    with pytest.raises(ValueError):
        workflow.JoinParams.model_validate(parameters)


def test_multiple_independent_branches_same_column_names_and_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(workflow, "DATA_DIR", tmp_path)
    intent = AnalysisIntent(goal="分別計算", requirements=[
        AnalysisRequirement(id="a", question="A", kind="comparison"),
        AnalysisRequirement(id="b", question="B", kind="comparison")])
    plan = ToolWorkflow.model_validate({"steps": [
        {"id": "sum_a", "tool": "aggregate", "inputs": ["data_a"], "purpose": "A 合計",
         "parameters": {"by": ["data_a::group"], "metrics": [{"column": "data_a::value", "operation": "sum", "output": "total"}]}},
        {"id": "sum_b", "tool": "aggregate", "inputs": ["data_b"], "purpose": "B 合計",
         "parameters": {"by": ["data_b::group"], "metrics": [{"column": "data_b::value", "operation": "sum", "output": "total"}]}}
    ], "outputs": [
        {"source": "sum_a", "requirement_ids": ["a"], "title": "A", "chart_type": "bar", "x": "data_a::group", "y": "total"},
        {"source": "sum_b", "requirement_ids": ["b"], "title": "B", "chart_type": "bar", "x": "data_b::group", "y": "total"}
    ], "explanation": "各自加總，不合併原始列"})
    frames = {"data_a": pd.DataFrame({"data_a::group": ["X", "X"], "data_a::value": [1, 2]}),
              "data_b": pd.DataFrame({"data_b::group": ["X"], "data_b::value": [9]})}
    workflow.validate_workflow(plan, {k: list(f.columns) for k, f in frames.items()}, intent)
    charts, _, _ = workflow.execute_workflow(frames, plan, lambda *_: AgentReview(approved=True, reason="正確"))
    assert [c.table[0]["total"] for c in charts] == [3, 9]
    assert [c.summary["source_row_counts"] for c in charts] == [{"data_a": 2}, {"data_b": 1}]
    with pytest.raises(ValueError, match="不存在"):
        workflow.validate_workflow(plan, {"data_a": list(frames["data_a"].columns)}, intent)
    monkeypatch.setattr(workflow, "MAX_CELLS", 1)
    with pytest.raises(ValueError, match="資源限制"):
        workflow.execute_workflow(frames, plan, lambda *_: None)
