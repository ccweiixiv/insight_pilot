"""window sorts by itself, so the plan must be able to state the direction and never lose it."""
import pandas as pd
import pytest

from backend.models import AnalysisIntent, ToolWorkflow
from backend.workflow import apply_tool, catalog, validate_workflow

SCORES = pd.DataFrame({"team": ["A", "B", "A", "B", "A"], "score": [75, 64, 92, 71, 90], "one": 1})


def rank(**parameters):
    result, notes = apply_tool("window", [SCORES], {
        "column": "one", "operation": "cumsum", "by": ["team"], "order_by": "score",
        "output": "place", **parameters}, version=2)
    return {(row.team, row.place): row.score for row in result.itertuples()}, notes


def test_descending_ranks_the_highest_first_within_each_group():
    places, notes = rank(ascending=False)
    assert places == {("A", 1): 92, ("A", 2): 90, ("A", 3): 75, ("B", 1): 71, ("B", 2): 64}
    assert "由大到小" in notes[0]


def test_default_stays_ascending():
    places, notes = rank()
    assert places == rank(ascending=True)[0]
    assert places["A", 1] == 75 and "由小到大" in notes[0]


def test_descending_lag_reads_the_next_larger_value():
    result, _ = apply_tool("window", [SCORES], {
        "column": "score", "operation": "lag", "by": ["team"], "order_by": "score",
        "ascending": False, "output": "ahead"}, version=2)
    assert result.set_index("score").ahead.dropna().to_dict() == {90: 92, 75: 90, 64: 71}


def plan(window, sort=None, between=()):
    steps = []
    if sort:
        steps.append({"id": "ordered", "tool": "sort", "inputs": ["source"], "parameters": sort, "purpose": "排序"})
    for tool, parameters in [*between, ("window", {
            "column": "one", "operation": "cumsum", "by": ["team"], "order_by": "score",
            "output": "place", **window})]:
        steps.append({"id": f"s{len(steps)}", "tool": tool, "parameters": parameters, "purpose": "計算",
                      "inputs": [steps[-1]["id"] if steps else "source"]})
    return ToolWorkflow.model_validate({
        "workflow_version": 2, "steps": steps, "explanation": "名次", "outputs": [{
            "source": steps[-1]["id"], "requirement_ids": ["q1"], "title": "名次", "chart_type": "table", "x": "team"}]})


def check(workflow):
    intent = AnalysisIntent.model_validate({"goal": "名次", "requirements": [
        {"id": "q1", "question": "名次", "kind": "comparison"}]})
    validate_workflow(workflow, list(SCORES.columns), intent)


DESCENDING = {"by": ["team", "score"], "ascending": False}
KEEP = ("filter", {"condition": {"op": "gt", "args": [
    {"op": "column", "column": "score"}, {"op": "literal", "value": 0}]}})


@pytest.mark.parametrize("between", [(), (KEEP,)])
def test_a_lost_descending_sort_is_rejected(between):
    with pytest.raises(ValueError, match="請在 window 明列 ascending"):
        check(plan({}, DESCENDING, between))


@pytest.mark.parametrize(("window", "sort"), [
    ({"ascending": False}, DESCENDING), ({"ascending": True}, DESCENDING), ({"ascending": False}, None),
    ({}, None), ({}, {"by": ["score"]}), ({}, {"by": ["team"], "ascending": False}),
])
def test_other_plans_are_accepted(window, sort):
    check(plan(window, sort))


def test_consecutive_periods_need_ascending_order():
    with pytest.raises(ValueError, match="由早到晚"):
        check(plan({"ascending": False, "require_consecutive": True, "period_grain": "month"}))


def test_catalog_tells_the_planner_about_the_direction():
    window = catalog(2)["window"]
    assert "ascending=false" in window["description"]
    assert "先前的 sort" in window["parameters"]["properties"]["ascending"]["description"]
