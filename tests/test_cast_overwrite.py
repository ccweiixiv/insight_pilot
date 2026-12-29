"""A cast may write back an existing column only when its values stay the same."""
import pandas as pd
import pytest

from backend.models import DagIntent, ToolWorkflow
from backend.semantics import validate_semantics
from backend.workflow import execute_workflow, validate_workflow

FRAME = pd.DataFrame({"month": ["2025-03", "2025-01", "2025-02"], "other": ["2024-01", "2024-02", "2024-03"],
                      "sales": [30, 10, 20]})
READ = ("cast", {"casts": [{"column": "month", "dtype": "date", "output": "day", "format": "YYYY-MM"}]})
WRITE = ("cast", {"casts": [{"column": "day", "dtype": "text", "output": "month", "format": "YYYY-MM"}]})
SUM = ("window", {"column": "sales", "operation": "cumsum", "by": [], "order_by": "day", "output": "running"})


def plan(*steps):
    built, previous = [], "source"
    for number, (tool, parameters) in enumerate(steps):
        built.append({"id": f"s{number}", "tool": tool, "inputs": [previous], "parameters": parameters, "purpose": "p"})
        previous = f"s{number}"
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2, "steps": built, "explanation": "e",
        "outputs": [{"source": previous, "requirement_ids": ["q1"], "title": "t", "chart_type": "table", "x": "month"}]})
    intent = DagIntent.model_validate({"goal": "g", "requirements": [{
        "id": "q1", "question": "q", "sources": ["source"], "required_columns": ["month"], "calculation": "c"}]})
    return workflow, intent


def check(*steps):
    workflow, intent = plan(*steps)
    validate_workflow(workflow, list(FRAME.columns), intent)
    return workflow, validate_semantics(workflow, {"source": FRAME})


def one_cast(column, dtype, output, date_format=None):
    return ("cast", {"casts": [{"column": column, "dtype": dtype, "output": output, "format": date_format}]})


def test_a_month_read_as_a_date_can_be_written_back():
    workflow, schemas = check(READ, SUM, WRITE)
    assert schemas["s2"]["fields"]["month"]["type"] == "text"
    charts, _, _ = execute_workflow({"source": FRAME}, workflow)
    rows = {row["month"]: row["running"] for row in charts[0].table}
    assert rows == {"2025-01": 10, "2025-02": 30, "2025-03": 60}


@pytest.mark.parametrize("between", [
    ("filter", {"condition": {"op": "gt", "args": [{"op": "column", "column": "sales"}, {"op": "literal", "value": 1}]}}),
    ("sort", {"by": ["day"]}),
    ("derive", {"columns": {"twice": {"op": "add", "args": [{"op": "column", "column": "sales"}] * 2}}}),
    ("project", {"columns": ["month", "day", "sales"]}),
    one_cast("sales", "text", "sales_text"),
])
def test_steps_that_keep_both_columns_may_lie_in_between(between):
    check(READ, between, WRITE)


def test_a_column_can_be_converted_in_place():
    _, schemas = check(one_cast("month", "date", "month", "YYYY-MM"))
    assert schemas["s0"]["fields"]["month"]["type"] == "date"


@pytest.mark.parametrize("steps", [
    [one_cast("sales", "text", "month")],  # another column's values
    [READ, one_cast("day", "text", "other", "YYYY-MM")],  # the date did not come from there
    [READ, one_cast("day", "text", "month", "%Y")],  # drops the month
    [READ, one_cast("day", "text", "month")],
    [one_cast("month", "date", "day"), WRITE],  # nobody stated how it was read
    [READ, ("date", {"operations": [{"column": "day", "operation": "shift", "periods": 1, "grain": "month",
                                     "output": "next"}]}), one_cast("next", "text", "month", "YYYY-MM")],
    [READ, ("project", {"columns": ["other", "day", "sales"], "rename": {"other": "month"}}), WRITE],
    [READ, ("derive", {"columns": {"month": {"op": "coalesce", "args": [
        {"op": "column", "column": "month"}, {"op": "literal", "value": "none"}]}}}), WRITE],
    [READ, ("cast", {"casts": [WRITE[1]["casts"][0], {"column": "month", "dtype": "text", "output": "copy"}]})],
    [one_cast("month", "date", "month", "YYYY-MM"), one_cast("month", "text", "month", "YYYY-MM")],
])
def test_any_other_overwrite_stays_rejected(steps):
    workflow, intent = plan(*steps)
    with pytest.raises(ValueError, match="覆寫既有欄位"):
        validate_workflow(workflow, list(FRAME.columns), intent)
