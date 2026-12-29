import pandas as pd
import pytest

from backend.models import AgentReview, DataConcern, ToolWorkflow
from backend.review_checks import occurs, settle_review

FRAMES = {"source": pd.DataFrame({
    "month": ["2025-01", "2025-02", "2025-04", "2025-05"], "dept": ["A", "A", "B", "B"],
    "score": [5.0, 0.0, None, 0.0], "note": ["x", " ", "y", None],
    "day": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-03"]),
})}


def concern(kind, **fields):
    return DataConcern.model_validate({"source": "source", "kind": kind, **fields})


def where(column, op, value=None):
    return {"column": column, "op": op, "value": value}


@pytest.mark.parametrize(("item", "expected"), [
    (concern("rows_match", conditions=[where("score", "eq", "0")]), True),
    (concern("rows_match", conditions=[where("score", "lt", "0")]), False),
    (concern("rows_match", conditions=[where("score", "is_null")]), True),
    (concern("rows_match", conditions=[where("dept", "is_null")]), False),
    (concern("rows_match", conditions=[where("note", "is_blank")]), True),
    (concern("rows_match", conditions=[where("dept", "is_blank")]), False),
    (concern("rows_match", conditions=[where("dept", "eq", "A"), where("score", "is_null")]), False),
    (concern("rows_match", conditions=[where("day", "gt", "2025-01-02")]), True),
    # Possible ranges that no row happens to fall in.
    (concern("rows_match", conditions=[where("score", "gt", "0"), where("score", "lt", "1")]), False),
    (concern("rows_match", conditions=[where("day", "gt", "2025-01-03"), where("day", "lt", "2025-02-01")]), False),
    # Department B has no score above zero; a missing score is not a match either.
    (concern("group_without_match", by=["dept"], conditions=[where("score", "gt", "0")]), True),
    (concern("group_without_match", by=["dept"], conditions=[where("score", "not_null")]), False),
    (concern("group_without_match", by=["dept"], conditions=[where("score", "ne", "5")]), False),
    # Without groups the question is whether the table has any such row at all.
    (concern("group_without_match", conditions=[where("dept", "eq", "A")]), False),
    (concern("group_without_match", conditions=[where("dept", "eq", "C")]), True),
    (concern("group_without_match", conditions=[where("dept", "eq", "B"), where("score", "gt", "0")]), True),
    (concern("period_gap", column="month", grain="month"), True),
    (concern("period_gap", column="month", grain="month", by=["dept"]), False),
    # Grouping by the period itself would leave no gap to find.
    (concern("period_gap", column="month", grain="month", by=["month"]), True),
    (concern("duplicate", by=["dept", "month"]), False),
    (concern("duplicate", by=["dept", "day"]), True),
])
def test_the_state_is_looked_up_in_the_source(item, expected):
    assert occurs(item, FRAMES) is expected


@pytest.mark.parametrize("item", [
    # The column has missing values but no empty text; "blank" may have meant either.
    concern("rows_match", conditions=[where("score", "is_blank")]),
    concern("rows_match"), concern("rows_match", conditions=[where("missing", "eq", "1")]),
    concern("rows_match", conditions=[where("score", "eq", "abc")]),
    concern("rows_match", conditions=[where("dept", "gt", "A")]),
    concern("rows_match", conditions=[where("score", "eq")]),
    # Nothing says what to look for, so the review more likely left out the groups it meant.
    concern("group_without_match", conditions=[where("score", "not_null")]),
    concern("group_without_match", conditions=[where("score", "ne", "0")]), concern("group_without_match"),
    concern("rows_match", conditions=[where("score", "lt", "0"), where("score", "ge", "101")]),
    concern("rows_match", conditions=[where("note", "is_null"), where("note", "is_blank")]),
    concern("rows_match", conditions=[where("dept", "eq", "C"), where("dept", "eq", "D")]),
    concern("rows_match", conditions=[where("day", "lt", "2025-01-01"), where("day", "gt", "2025-02-01")]),
    concern("period_gap", column="month", grain="month", by=["day", "score"]),
    concern("period_gap", column="note", grain="month"), concern("period_gap", column="month"),
    concern("duplicate"), concern("duplicate", by=["dept"]).model_copy(update={"source": "step_1"}),
])
def test_a_state_that_cannot_be_checked_is_unknown(item):
    assert occurs(item, FRAMES) is None


def test_the_review_may_use_either_name_for_a_source_and_its_columns():
    dataset = "0123456789abcdef0123456789abcdef"
    for name in ("source", dataset, f"data_{dataset}"):
        for column in ("score", f"data_{dataset}::score"):
            item = concern("rows_match", conditions=[where(column, "is_null")]).model_copy(update={"source": name})
            assert occurs(item, FRAMES) is True
    other = "f" * 32
    frames = {f"data_{key}": pd.DataFrame({f"data_{key}::score": values})
              for key, values in ((dataset, [1.0, None]), (other, [1.0, 2.0]))}
    for key, expected in ((dataset, True), (other, False), ("a" * 32, None)):
        for column in ("score", f"data_{key}::score"):
            item = concern("rows_match", conditions=[where(column, "is_null")]).model_copy(
                update={"source": f"data_{key}"})
            assert occurs(item, frames) is expected
    # A column of another source must not be read as this one's.
    mixed = concern("rows_match", conditions=[where(f"data_{other}::score", "is_null")]).model_copy(
        update={"source": f"data_{dataset}"})
    assert occurs(mixed, frames) is None


def test_a_gap_is_looked_for_within_the_groups_the_plan_uses():
    frames = {"source": pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03", "2025-01", "2025-03"],
                                      "store": ["A", "A", "A", "B", "B"]})}
    item = concern("period_gap", column="month", grain="month")

    def plan(by):
        return ToolWorkflow.model_validate({
            "workflow_version": 2, "explanation": "測試",
            "steps": [{"id": "w", "tool": "window", "inputs": ["source"], "purpose": "測試", "parameters": {
                "column": "month", "operation": "lag", "by": by, "order_by": "month", "output": "previous"}}],
            "outputs": [{"source": "w", "requirement_ids": ["q1"], "title": "結果",
                         "chart_type": "table", "x": "month"}]})

    assert occurs(item, frames) is False
    assert occurs(item, frames, plan(["store"])) is True
    assert occurs(item, frames, plan(["year_made_by_the_plan"])) is False


NONE_NEGATIVE = concern("rows_match", conditions=[where("score", "lt", "0")])
SOME_ZERO = concern("rows_match", conditions=[where("score", "eq", "0")])
UNKNOWN = concern("rows_match", conditions=[where("missing", "is_null")])


@pytest.mark.parametrize(("concerns", "approved"), [
    ([], False), ([NONE_NEGATIVE], True), ([SOME_ZERO], False), ([UNKNOWN], False),
    ([NONE_NEGATIVE, SOME_ZERO], False), ([NONE_NEGATIVE, UNKNOWN], False),
])
def test_only_worries_that_all_fail_to_occur_are_dismissed(concerns, approved):
    review = AgentReview(approved=False, reason="分數可能為負", target="clarification",
                         clarification_question="負分怎麼處理？", clarification_options=["排除", "保留"],
                         data_concerns=concerns)
    settled = settle_review(review, FRAMES)
    assert settled.approved is approved
    if approved:
        assert "分數可能為負" in settled.reason and settled.clarification_question is None
    else:
        assert settled is review


@pytest.mark.parametrize(("problem", "approved"), [("月份沒有寫成 YYYY-MM", False), (None, True), (" ", True)])
def test_clearing_the_data_worry_does_not_clear_another_problem(problem, approved):
    review = AgentReview(approved=False, reason="分數可能為負", data_concerns=[NONE_NEGATIVE], other_problem=problem)
    assert settle_review(review, FRAMES).approved is approved


def test_an_approval_is_left_alone():
    review = AgentReview(approved=True, reason="符合")
    assert settle_review(review, FRAMES) is review


@pytest.mark.parametrize(("item", "expected"), [
    # Department A is there; that B is not A says nothing.
    (concern("group_without_match", by=["dept"], conditions=[where("dept", "eq", "A")]), False),
    (concern("group_without_match", by=["dept"], conditions=[where("dept", "eq", "C")]), True),
    (concern("group_without_match", by=["dept"], conditions=[where("dept", "eq", "A"), where("score", "gt", "0")]), False),
    (concern("group_without_match", by=["dept"], conditions=[where("dept", "eq", "B"), where("score", "gt", "0")]), True),
    # The other groups still count, within the fixed one.
    (concern("group_without_match", by=["dept", "month"],
             conditions=[where("dept", "eq", "A"), where("score", "not_null")]), False),
    (concern("group_without_match", by=["dept", "month"],
             conditions=[where("dept", "eq", "B"), where("score", "not_null")]), True),
    (concern("group_without_match", by=["dept", "month"],
             conditions=[where("dept", "eq", "C"), where("score", "not_null")]), True),
])
def test_a_group_the_conditions_fix_is_the_only_one_looked_at(item, expected):
    assert occurs(item, FRAMES) is expected


def column(name):
    return {"op": "column", "column": name}


def is_(name, value, op="eq"):
    return {"op": op, "args": [column(name), {"op": "literal", "value": value}]}


VALID = {"op": "not", "args": [{"op": "is_null", "args": [column("score")]}]}


def step(name, tool, source, **parameters):
    return {"id": name, "tool": tool, "inputs": [source], "parameters": parameters, "purpose": "步驟"}


def plan(*steps, outputs=None):
    return ToolWorkflow.model_validate({"workflow_version": 2, "explanation": "說明", "steps": list(steps), "outputs": [
        {"source": name, "requirement_ids": ["r1"], "title": "表", "chart_type": "table", "x": "dept"}
        for name in outputs or [steps[-1]["id"]]]})


def count(name, source):
    return step(name, "aggregate", source, by=[], metrics=[{"operation": "row_count", "output": "n"}])


ONLY_VALID_A = plan(step("keep", "filter", "source", condition={"op": "and", "args": [is_("dept", "A"), VALID]}),
                    count("total", "keep"))


@pytest.mark.parametrize(("workflow", "conditions", "expected"), [
    # The plan is made for these rows, so the worry can only be that there are none.
    (ONLY_VALID_A, [where("dept", "eq", "A"), where("score", "not_null")], False),
    (ONLY_VALID_A, [where("dept", "eq", "A")], False),
    (plan(step("keep", "filter", "source", condition=is_("dept", "C")), count("total", "keep")),
     [where("dept", "eq", "C")], True),
    # The same split over two filters, with a step between that leaves every row in place.
    (plan(step("dept_a", "filter", "source", condition=is_("dept", "A")),
          step("flag", "derive", "dept_a", columns={"high": is_("score", 1, "gt")}),
          step("keep", "filter", "flag", condition=VALID), count("total", "keep")),
     [where("dept", "eq", "A"), where("score", "not_null")], False),
    # Not what the plan filters for: the rows themselves are the worry, as before.
    (ONLY_VALID_A, [where("score", "eq", "0")], True),
    (ONLY_VALID_A, [where("dept", "eq", "A"), where("score", "eq", "0")], True),
    (plan(count("total", "source")), [where("dept", "eq", "A")], True),
    # Another path uses all rows.
    (plan(step("keep", "filter", "source", condition=is_("dept", "A")), count("part", "keep"),
          count("total", "source"), outputs=["part", "total"]), [where("dept", "eq", "A")], True),
    # Either department passes this filter.
    (plan(step("keep", "filter", "source", condition={"op": "or", "args": [is_("dept", "A"), is_("dept", "B")]}),
          count("total", "keep")), [where("dept", "eq", "A")], True),
    # The filter is about a column the plan wrote over, or comes after the rows were combined.
    (plan(step("rewrite", "derive", "source", columns={"dept": {"op": "literal", "value": "A"}}),
          step("keep", "filter", "rewrite", condition=is_("dept", "A")), count("total", "keep")),
     [where("dept", "eq", "A")], True),
    (plan(step("groups", "aggregate", "source", by=["dept"], metrics=[{"operation": "row_count", "output": "n"}]),
          step("keep", "filter", "groups", condition=is_("dept", "A"))), [where("dept", "eq", "A")], True),
])
def test_rows_the_whole_plan_is_made_for_are_a_worry_only_when_missing(workflow, conditions, expected):
    assert occurs(concern("rows_match", conditions=conditions), FRAMES, workflow) is expected
