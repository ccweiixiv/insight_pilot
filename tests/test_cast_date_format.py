"""cast can write a date column as text in a stated format."""
import pandas as pd
import pytest

from backend.contracts import ContractError
from backend.models import ToolWorkflow
from backend.semantics import validate_semantics
from backend.workflow import apply_tool


def cast(values, dtype="text", **extra):
    item = {"column": "d", "dtype": dtype, "output": "out", **extra}
    return apply_tool("cast", [pd.DataFrame({"d": values})], {"casts": [item]}, version=2)[0]["out"]


DATES = pd.to_datetime(["2025-04-03 09:05", None, "2025-11-20 18:00"])


@pytest.mark.parametrize(("date_format", "first", "last"), [
    ("YYYY-MM", "2025-04", "2025-11"),
    ("DD/MM/YYYY", "03/04/2025", "20/11/2025"),
    ("YYYYQn", "2025Q2", "2025Q4"),
    ("%Y年%m月", "2025年04月", "2025年11月"),
    ("%Y-%m-%dT%H:%M", "2025-04-03T09:05", "2025-11-20T18:00"),
])
def test_dates_are_written_in_the_stated_format_and_gaps_stay_empty(date_format, first, last):
    out = cast(DATES, format=date_format)
    assert [out[0], out[2]] == [first, last]
    assert pd.isna(out[1])
    assert not pd.api.types.is_datetime64_any_dtype(out)


@pytest.mark.parametrize("dtype", ["date", "text"])
@pytest.mark.parametrize("date_format", ["YYYYMMDD", "mixed", "strptime:%d/%m/%Y", "YYYY年"])
def test_a_format_that_would_not_work_is_rejected_with_the_choices(dtype, date_format):
    with pytest.raises(ValueError, match="YYYY-MM"):
        cast(["2025-04-03"], dtype=dtype, format=date_format)


def test_format_is_still_refused_for_numbers():
    with pytest.raises(ValueError, match="format 只適用"):
        cast(["1"], dtype="number", format="YYYY-MM")


def workflow(*steps):
    return ToolWorkflow.model_validate({"workflow_version": 2, "steps": [
        {"id": name, "tool": tool, "inputs": [source], "parameters": parameters, "purpose": "p"}
        for name, tool, source, parameters in steps], "outputs": [
        {"source": steps[-1][0], "requirement_ids": ["r"], "title": "t", "chart_type": "table", "x": "month"}],
        "explanation": "e"})


def test_plan_check_wants_a_real_date_before_formatting():
    frames = {"source": pd.DataFrame({"d": ["03/04/2025"]})}
    as_text = {"casts": [{"column": "d", "dtype": "text", "output": "month", "format": "YYYY-MM"}]}
    with pytest.raises(ContractError, match="必須先 cast 為日期"):
        validate_semantics(workflow(("month", "cast", "source", as_text)), frames)
    parse = {"casts": [{"column": "d", "dtype": "date", "output": "day", "format": "DD/MM/YYYY"}]}
    as_text["casts"][0]["column"] = "day"
    tables = validate_semantics(workflow(("day", "cast", "source", parse), ("month", "cast", "day", as_text)), frames)
    assert tables["month"]["fields"]["month"]["type"] == "text"
