"""Unit conversions are computed by the program, and factors a planner writes itself are refused."""
from fractions import Fraction
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from backend.contracts import ContractError
from backend.models import ToolWorkflow
from backend.semantics import validate_semantics
from backend.units import check_written_factors, describe, factor, same_scale
from backend.workflow import Expr, apply_tool


def column(name="a"):
    return {"op": "column", "column": name}


def number(value):
    return {"op": "literal", "value": value}


def op(name, *args, **fields):
    return {"op": name, "args": list(args), **fields}


def convert(item, source, target):
    return op("convert_unit", item, from_unit=source, to_unit=target)


@pytest.mark.parametrize(("source", "target", "expected"), [
    ("仟元", "億元", Fraction(1, 10**5)), ("新臺幣仟元", "億元", Fraction(1, 10**5)),
    ("元", "萬元", Fraction(1, 10**4)), ("萬元", "億元", Fraction(1, 10**4)), ("億元", "百萬元", 100),
    ("仟元", "千元", 1), ("千美元", "億美元", Fraction(1, 10**5)), ("公斤", "公噸", Fraction(1, 1000)),
    ("KG", "公克", 1000), ("萬公噸", "公斤", 10**7), ("分鐘", "小時", Fraction(1, 60)),
    ("人", "萬人", Fraction(1, 10**4)), ("張", "股", 1000), ("仟元/坪", "萬元/坪", Fraction(1, 10)),
    ("元/公斤", "元/公噸", 1000), ("千克", "公斤", 1),
])
def test_factor(source, target, expected):
    assert factor(source, target) == expected


@pytest.mark.parametrize(("source", "target"), [("仟元", "公斤"), ("美元", "元"), ("坪", "平方公尺"), ("元/坪", "元")])
def test_different_kinds_of_unit_are_not_converted(source, target):
    with pytest.raises(ValueError, match="不是同一種單位"):
        factor(source, target)
    with pytest.raises(ValidationError):
        Expr.model_validate(convert(column(), source, target))


def test_a_conversion_is_computed_and_reported():
    frame = pd.DataFrame({"a": [5472054.0, None]})
    result, notes = apply_tool("derive", [frame], {"columns": {"b": convert(column(), "仟元", "億元")}}, 2)
    assert result["b"].tolist()[0] == 54.72054 and pd.isna(result["b"][1])
    assert notes == ["單位換算：仟元換成億元，除以 100,000"] == [describe("仟元", "億元")]


@pytest.mark.parametrize("fields", [{}, {"from_unit": "仟元"}, {"to_unit": "億元"}])
def test_both_units_are_required(fields):
    with pytest.raises(ValidationError):
        Expr.model_validate(op("convert_unit", column(), **fields))


def test_units_belong_to_conversions_only():
    with pytest.raises(ValidationError):
        Expr.model_validate({**column(), "from_unit": "仟元", "to_unit": "億元"})


def plan(*derived):
    steps = [{"id": f"s{index}", "tool": "derive", "inputs": ["source" if not index else f"s{index - 1}"],
              "parameters": {"columns": {f"r{index}": expr}}, "purpose": "p"} for index, expr in enumerate(derived)]
    return ToolWorkflow.model_validate({
        "workflow_version": 2, "steps": steps, "explanation": "e",
        "outputs": [{"source": steps[-1]["id"], "requirement_ids": ["q"], "title": "t", "chart_type": "table",
                     "x": "a", "y": None, "series": None, "percent": False}]})


def intent(question):
    return SimpleNamespace(requirements=[SimpleNamespace(question=question, evidence_quotes=[question])])


@pytest.mark.parametrize("expr", [
    op("divide", column(), number(10_000)), op("divide", column(), number(100_000)),
    op("multiply", column(), number(0.00001)), op("multiply", number(1000), column()),
    op("divide", op("subtract", column(), column("b")), number(10**8)),
    op("case_when", op("gt", column(), number(0)), op("divide", column(), number(1000)), number(None)),
])
def test_a_written_factor_is_refused(expr):
    with pytest.raises(ValueError, match="convert_unit"):
        check_written_factors(plan(expr), intent("營收是多少億元？"))


@pytest.mark.parametrize(("question", "expr"), [
    # Percentages, bases of a rate, and ordinary numbers.
    ("占比多少？", op("multiply", op("divide", column(), column("b")), number(100))),
    ("發生率多少？", op("multiply", op("divide", column(), column("b")), number(100_000))),
    ("發生率多少？", op("divide", column(), op("divide", column("b"), number(100_000)))),
    ("加計手續費", op("add", column(), number(1000))), ("打八折", op("multiply", column(), number(0.8))),
    ("時薪換算", op("divide", column(), number(60))),
    # The user gave the number.
    ("每人發 1,000 元獎金，合計多少？", op("multiply", column(), number(1000))),
    ("每十萬人口幾件？", op("divide", column(), number(100_000))),
    ("每 1 萬元對應幾點？", op("divide", column(), number(10_000))),
    ("多少億元？", convert(column(), "仟元", "億元")),
])
def test_other_numbers_are_left_alone(question, expr):
    check_written_factors(plan(expr), intent(question))


def check(expr, **units):
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
    profile = SimpleNamespace(columns=[SimpleNamespace(name=name, unit=units.get(name, "")) for name in frame])
    return validate_semantics(plan(expr), {"source": frame}, {"source": profile})["s0"]["fields"]["r0"]["units"]


def test_the_stated_unit_of_a_column_must_match():
    assert check(convert(column(), "千元", "億元"), a="仟元") == ["億元"]
    assert check(convert(column(), "仟元", "億元")) == ["億元"]
    with pytest.raises(ContractError, match="來源欄位的單位是「萬元」"):
        check(convert(column(), "仟元", "億元"), a="萬元")


def test_values_of_different_size_are_not_added():
    both = [convert(column(), "仟元", "億元"), convert(column("b"), "萬元", "億元")]
    assert check(op("subtract", *both), a="仟元", b="萬元") == ["億元"]
    with pytest.raises(ContractError, match="兩邊單位不同"):
        check(op("subtract", column(), column("b")), a="仟元", b="萬元")
    check(op("subtract", column(), column("b")), a="仟元")


@pytest.mark.parametrize("unit", ["", "%", "/", "元/", "分（滿分 100）"])
def test_free_text_units_do_not_break_the_check(unit):
    assert same_scale(unit, "仟元") is True
