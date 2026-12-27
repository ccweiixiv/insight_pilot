import pandas as pd
import pytest

from backend.models import AgentReview, DataConcern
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
    # Department B has no score above zero; a missing score is not a match either.
    (concern("group_without_match", by=["dept"], conditions=[where("score", "gt", "0")]), True),
    (concern("group_without_match", by=["dept"], conditions=[where("score", "not_null")]), False),
    (concern("group_without_match", by=["dept"], conditions=[where("score", "ne", "5")]), False),
    (concern("period_gap", column="month", grain="month"), True),
    (concern("period_gap", column="month", grain="month", by=["dept"]), False),
    (concern("duplicate", by=["dept", "month"]), False),
    (concern("duplicate", by=["dept", "day"]), True),
])
def test_the_state_is_looked_up_in_the_source(item, expected):
    assert occurs(item, FRAMES) is expected


@pytest.mark.parametrize("item", [
    concern("rows_match"), concern("rows_match", conditions=[where("missing", "eq", "1")]),
    concern("rows_match", conditions=[where("score", "eq", "abc")]),
    concern("rows_match", conditions=[where("dept", "gt", "A")]),
    concern("rows_match", conditions=[where("score", "eq")]),
    concern("group_without_match", conditions=[where("score", "gt", "0")]),
    concern("period_gap", column="note", grain="month"), concern("period_gap", column="month"),
    concern("duplicate"), concern("duplicate", by=["dept"]).model_copy(update={"source": "step_1"}),
])
def test_a_state_that_cannot_be_checked_is_unknown(item):
    assert occurs(item, FRAMES) is None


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


def test_an_approval_is_left_alone():
    review = AgentReview(approved=True, reason="符合")
    assert settle_review(review, FRAMES) is review
