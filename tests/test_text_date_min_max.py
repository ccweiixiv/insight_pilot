"""aggregate min/max and window lag/lead on date and text columns."""
import pandas as pd
import pytest

from backend.contracts import ContractError
from backend.models import ToolWorkflow
from backend.semantics import validate_semantics
from backend.workflow import apply_tool

ORDERS = pd.DataFrame({
    "customer": ["甲", "乙", "甲", "乙", None], "order_no": ["Z2", "Z1", None, "Z4", "Z5"],
    "day": pd.to_datetime(["2025-12-01", "2025-03-08", "2025-04-03", None, "2025-01-01"]),
    "amount": [10, 20, 30, 40, 50]})


def aggregate(frame, by, operation, column):
    out, notes = apply_tool("aggregate", [frame], {
        "by": by, "metrics": [{"column": column, "operation": operation, "output": "out"}]}, version=2)
    return out, notes


def test_dates_give_the_earliest_and_latest_per_group():
    latest, notes = aggregate(ORDERS, ["customer"], "max", "day")
    assert latest.set_index("customer").out[["甲", "乙"]].tolist() == [
        pd.Timestamp("2025-12-01"), pd.Timestamp("2025-03-08")]
    assert len(latest) == 3  # the group without a customer is kept
    assert "缺值" in notes[0]
    assert aggregate(ORDERS, [], "min", "day")[0].out.tolist() == [pd.Timestamp("2025-01-01")]


def test_text_ignores_gaps_and_an_empty_group_stays_empty():
    frame = pd.DataFrame({"id": ["a", "a", "b"], "channel": [None, "轉帳", None]})
    out, _ = aggregate(frame, ["id"], "min", "channel")
    assert out.out[0] == "轉帳" and pd.isna(out.out[1])
    assert aggregate(frame, [], "max", "channel")[0].out.tolist() == ["轉帳"]


def test_grouping_by_the_measured_column_or_by_two_columns_still_works():
    assert aggregate(ORDERS, ["order_no"], "max", "order_no")[0].out.dropna().tolist() == ["Z1", "Z2", "Z4", "Z5"]
    out, _ = aggregate(ORDERS, ["customer", "order_no"], "sum", "amount")
    assert list(out) == ["customer", "order_no", "out"] and out.out.sum() == 150


@pytest.mark.parametrize("values", [["9", "10"], ["2025/4/3", "2025/12/1"], ["03/04/2025", "25/01/2025"],
                                    ["2025-04", "2025/03"]])
def test_text_that_sorts_wrongly_is_refused(values):
    frame = pd.DataFrame({"d": values})
    with pytest.raises(ValueError, match="cast"):
        aggregate(frame, [], "max", "d")
    with pytest.raises(ContractError, match="cast"):
        check(frame, "aggregate", {"by": [], "metrics": [{"column": "d", "operation": "max", "output": "out"}]})


@pytest.mark.parametrize("values", [["2025-04-03", "2025-12-01"], ["2025-04", "2025-12"], ["2025Q1", "2025Q4"],
                                    ["Z1", "Z2"], ["2025-04-03 09:00", "2025-04-03 10:00"]])
def test_text_that_sorts_correctly_is_accepted(values):
    frame = pd.DataFrame({"d": values})
    assert aggregate(frame, [], "max", "d")[0].out.tolist() == [values[1]]


@pytest.mark.parametrize("operation", ["sum", "mean", "median", "std"])
@pytest.mark.parametrize("column", ["day", "order_no"])
def test_other_statistics_still_need_numbers(operation, column):
    with pytest.raises(ValueError, match="數值"):
        aggregate(ORDERS, ["customer"], operation, column)
    with pytest.raises(ContractError, match="數值"):
        check(ORDERS, "aggregate", {"by": ["customer"], "metrics": [
            {"column": column, "operation": operation, "output": "out"}]})


@pytest.mark.parametrize("column", ["order_no", "day"])
def test_the_first_row_per_group_can_be_found_with_lag(column):
    frame = pd.DataFrame({"order_no": ["P4", "P4", "P1"], "n": [1, 2, 3],
                          "day": pd.to_datetime(["2025-06-02", "2025-06-01", "2025-06-01"])})
    out, _ = apply_tool("window", [frame], {"column": column, "operation": "lag", "by": ["order_no"],
                                            "order_by": "day", "output": "previous"}, version=2)
    assert sorted(out[out.previous.isna()].n) == [2, 3]


def check(frame, tool, parameters):
    workflow = ToolWorkflow.model_validate({"workflow_version": 2, "steps": [
        {"id": "s", "tool": tool, "inputs": ["source"], "parameters": parameters, "purpose": "p"}], "outputs": [
        {"source": "s", "requirement_ids": ["r"], "title": "t", "chart_type": "table", "x": "out"}],
        "explanation": "e"})
    return validate_semantics(workflow, {"source": frame})["s"]["fields"]["out"]["type"]


def test_plan_check_keeps_the_type_of_the_column():
    latest = {"by": ["customer"], "metrics": [{"column": "day", "operation": "max", "output": "out"}]}
    lag = {"column": "order_no", "operation": "lag", "by": ["customer"], "order_by": "day", "output": "out"}
    assert check(ORDERS, "aggregate", latest) == "date"
    assert check(ORDERS, "window", lag) == "text"
    with pytest.raises(ContractError, match="數值"):
        check(ORDERS, "window", {**lag, "operation": "cumsum"})


def test_picking_one_text_value_is_disclosed_only_when_the_group_disagrees():
    frame = pd.DataFrame({"id": ["P1", "P1", "P2", "P2"], "channel": ["轉帳", "轉帳", "超商", "信用卡"],
                          "amount": [1, 1, 2, 2]})
    notes = aggregate(frame, ["id"], "min", "channel")[1]
    assert len(notes) == 1 and "channel 有 1 組含不同的值" in notes[0]
    assert aggregate(frame[:2], ["id"], "min", "channel")[1] == []
    assert "1 組" in aggregate(frame, [], "max", "channel")[1][0]
    assert aggregate(ORDERS.dropna(), ["customer"], "max", "day")[1] == []
    assert aggregate(frame, ["channel"], "max", "amount")[1] == []
