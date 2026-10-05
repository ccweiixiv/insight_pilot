import pandas as pd
import pytest

from backend.analysis import execute_plan
from backend.models import AnalysisPlan, ChartSpec, FilterSpec
from backend.plan_compat import upgrade_legacy_survival_rate


def test_grouped_bar_uses_all_matching_rows() -> None:
    frame = pd.DataFrame({"category": ["A", "A", "B", "B"], "revenue": [2, 3, 10, None]})
    plan = AnalysisPlan(goal="比較營收", steps=["加總"], charts=[ChartSpec(
        title="營收", chart_type="bar", x="category", y="revenue", aggregation="sum")])
    charts, limitations = execute_plan(frame, plan)
    assert {row["category"]: row["revenue"] for row in charts[0].table} == {"A": 5.0, "B": 10.0}
    assert charts[0].summary["highest"]["category"] == "B"
    assert limitations == ["圖表排除 1 筆必要欄位缺值資料"]


def test_date_bucket_and_filter() -> None:
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-20", "2025-02-02"]),
                          "type": ["A", "A", "B"], "value": [5, 6, 7]})
    plan = AnalysisPlan(goal="月度 A 類", steps=["篩選"], charts=[ChartSpec(
        title="趨勢", chart_type="line", x="date", y="value", aggregation="sum",
        date_grain="month", filters=[FilterSpec(column="type", op="eq", value="A")])])
    charts, _ = execute_plan(frame, plan)
    assert len(charts[0].table) == 1
    assert charts[0].table[0]["value"] == 11


def test_missing_column_fails() -> None:
    frame = pd.DataFrame({"a": [1]})
    plan = AnalysisPlan(goal="test", steps=[], charts=[ChartSpec(title="test", chart_type="bar", x="missing")])
    with pytest.raises(ValueError, match="找不到欄位"):
        execute_plan(frame, plan)


def test_share_is_based_on_full_grouped_total_before_top_n() -> None:
    frame = pd.DataFrame({"category": ["A", "B", "C"], "value": [60, 30, 10]})
    plan = AnalysisPlan(goal="占比", steps=[], charts=[ChartSpec(
        title="占比", chart_type="bar", x="category", y="value", aggregation="sum",
        transform="share", top_n=2)])
    charts, _ = execute_plan(frame, plan)
    assert {row["category"]: row["value"] for row in charts[0].table} == {"A": 60, "B": 30}


def test_growth_omits_zero_denominator() -> None:
    frame = pd.DataFrame({"month": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"]),
                          "value": [0, 20, 30]})
    plan = AnalysisPlan(goal="成長", steps=[], charts=[ChartSpec(
        title="成長", chart_type="line", x="month", y="value", aggregation="sum",
        date_grain="month", transform="growth")])
    charts, notes = execute_plan(frame, plan)
    assert len(charts[0].table) == 1
    assert charts[0].table[0]["value"] == 50
    assert any("分母為零" in note for note in notes)


def test_grouped_death_rate_uses_each_sex_total_as_denominator() -> None:
    frame = pd.DataFrame({"Sex": ["female", "female", "female", "male", "male", "male"],
                          "Survived": [1, 1, 0, 0, 0, 1]})
    plan = AnalysisPlan(goal="各性別死亡率", steps=[], charts=[ChartSpec(
        title="死亡率", chart_type="bar", x="Sex", aggregation="count", transform="rate",
        rate_filter=FilterSpec(column="Survived", op="eq", value="0"))])
    charts, _ = execute_plan(frame, plan)
    rows = {row["Sex"]: row for row in charts[0].table}
    assert rows["female"]["matching_count"] == 1
    assert rows["female"]["total_count"] == 3
    assert rows["female"]["rate_percent"] == pytest.approx(100 / 3)
    assert rows["male"]["rate_percent"] == pytest.approx(200 / 3)
    assert "total" not in charts[0].summary


def test_legacy_titanic_plan_is_presented_and_executed_as_rate() -> None:
    old = AnalysisPlan(goal="每個 Sex 的死亡人數 ÷ 該 Sex 的總人數；Survived=0 代表死亡，計算死亡率",
                       steps=[], charts=[ChartSpec(title="男女死亡率", chart_type="bar", x="Sex",
                                                   y="Survived", aggregation="count",
                                                   filters=[FilterSpec(column="Survived", op="eq", value="0")])])
    upgraded = upgrade_legacy_survival_rate(old)
    assert upgraded.charts[0].transform == "rate"
    assert upgraded.charts[0].rate_filter.value == "0"
    assert upgraded.charts[0].filters == []
    assert old.charts[0].transform == "none"
