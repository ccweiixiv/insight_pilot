import pandas as pd
import pytest

from backend.analysis import execute_plan
from backend.models import AnalysisPlan, ChartSpec, FilterSpec
from backend.plan_compat import upgrade_legacy_survival_rate
from backend.storage import profile_frame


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


def test_date_bucket_accepts_quarter_text_and_reports_invalid_values() -> None:
    frame = pd.DataFrame({"period": ["2025Q1", "bad", "2025Q2"], "value": [10, 99, 20]})
    plan = AnalysisPlan(goal="季度趨勢", steps=[], charts=[ChartSpec(
        title="趨勢", chart_type="line", x="period", y="value", aggregation="sum",
        date_grain="quarter")])
    charts, limitations = execute_plan(frame, plan)
    assert [row["value"] for row in charts[0].table] == [10, 20]
    assert any("1 筆非空值無法轉成日期" in note for note in limitations)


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


def test_correlation_heatmap_uses_all_numeric_columns_and_exports_matrix() -> None:
    frame = pd.DataFrame({"A": [1, 2, 3, 4], "B": [2, 4, 6, 8],
                          "C": [8, 6, 4, 2], "group": ["x", "x", "y", "y"]})
    plan = AnalysisPlan(goal="交叉比較欄位相關性", steps=[], charts=[ChartSpec(
        title="相關矩陣", chart_type="heatmap")])
    charts, limitations = execute_plan(frame, plan)
    chart = charts[0]
    assert chart.summary["numeric_columns"] == ["A", "B", "C"]
    assert chart.summary["pair_count"] == 3
    assert chart.summary["strongest_positive"]["value"] == pytest.approx(1)
    assert chart.summary["strongest_negative"]["value"] == pytest.approx(-1)
    assert {row["column"]: row["C"] for row in chart.table} == {"A": -1, "B": -1, "C": 1}
    assert limitations == []


def test_correlation_heatmap_skips_constant_column_and_uses_pairwise_valid_rows() -> None:
    frame = pd.DataFrame({"A": [1, 2, 3, 4], "B": [2, 4, None, 8],
                          "C": [4, 3, 2, 1], "constant": [1, 1, 1, 1]})
    plan = AnalysisPlan(goal="欄位相關性", steps=[], charts=[ChartSpec(
        title="相關矩陣", chart_type="heatmap")])
    charts, limitations = execute_plan(frame, plan)
    assert charts[0].summary["numeric_columns"] == ["A", "B", "C"]
    assert charts[0].table[0]["B"] == pytest.approx(1)
    assert len(limitations) == 2


def test_correlation_heatmap_requires_two_varying_numeric_columns() -> None:
    frame = pd.DataFrame({"A": [1, 2, 3], "constant": [4, 4, 4]})
    plan = AnalysisPlan(goal="欄位相關性", steps=[], charts=[ChartSpec(
        title="相關矩陣", chart_type="heatmap")])
    with pytest.raises(ValueError, match="兩個有變化的數值欄位"):
        execute_plan(frame, plan)


def test_correlation_scope_filters_rows_and_selected_columns() -> None:
    frame = pd.DataFrame({"Sex": ["female", "female", "female", "male", "male"],
                          "Age": [20, 30, 40, 30, 40], "Fare": [10, 20, 30, 50, 20],
                          "Extra": [9, 8, 7, 6, 5]})
    profile = profile_frame(frame, "test", "test", None)
    plan = AnalysisPlan(goal="只看女性的 Age、Fare 相關性", steps=[], charts=[ChartSpec(
        title="相關矩陣", chart_type="heatmap", columns=["Age", "Fare"],
        filters=[FilterSpec(column="Sex", op="eq", value="female")])])
    charts, _ = execute_plan(frame, plan, profile=profile)
    assert charts[0].summary["numeric_columns"] == ["Age", "Fare"]
    assert charts[0].table[0]["Fare"] == pytest.approx(1)
    assert charts[0].summary["source_rows"] == 5
    assert charts[0].summary["filtered_rows"] == 3


def test_correlation_default_excludes_identifiers_but_includes_numeric_categories() -> None:
    frame = pd.DataFrame({"PassengerId": [1, 2, 3, 4], "Pclass": [1, 2, 3, 1],
                          "Survived": [1, 0, 1, 0], "Age": [20, 30, 40, 50],
                          "Fare": [10, 20, 40, 80]})
    profile = profile_frame(frame, "test", "test", None)
    assert {c.name: c.role for c in profile.columns} == {
        "PassengerId": "identifier", "Pclass": "category", "Survived": "category",
        "Age": "measure", "Fare": "measure"}
    plan = AnalysisPlan(goal="相關性", steps=[], charts=[ChartSpec(
        title="相關矩陣", chart_type="heatmap")])
    charts, notes = execute_plan(frame, plan, profile=profile)
    assert charts[0].summary["numeric_columns"] == ["Pclass", "Survived", "Age", "Fare"]
    assert any("PassengerId" in note and "未納入識別碼" in note for note in notes)
    assert any("Pclass" in note and "編碼" in note for note in notes)


def test_low_cardinality_counts_are_included_and_explicit_scope_is_respected() -> None:
    frame = pd.DataFrame({"PassengerId": range(1, 31), "SibSp": [0, 1, 2] * 10,
                          "Parch": [0, 0, 1] * 10, "Age": range(20, 50),
                          "Fare": range(10, 40), "Name": ["person"] * 30})
    profile = profile_frame(frame, "test", "test", None)
    assert {c.name: c.role for c in profile.columns}["SibSp"] == "category"
    for selected in (None, ["SibSp", "Parch", "Age", "Fare"], ["Age", "Fare"], ["PassengerId", "Age"]):
        plan = AnalysisPlan(goal="相關性", steps=[], charts=[ChartSpec(
            title="相關矩陣", chart_type="heatmap", columns=selected)])
        charts, notes = execute_plan(frame, plan, profile=profile)
        assert charts[0].summary["numeric_columns"] == (selected or ["SibSp", "Parch", "Age", "Fare"])
        assert any("非數值" in note and "Name" in note for note in notes)
        if selected == ["Age", "Fare"]:
            assert any("未列入本次分析範圍" in note and "SibSp" in note for note in notes)
        elif selected == ["PassengerId", "Age"]:
            assert any("本次包含識別碼" in note for note in notes)
        else:
            assert any("未納入識別碼" in note and "PassengerId" in note for note in notes)


def test_second_grouping_supports_stacked_bars_and_pivot_matrix() -> None:
    frame = pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb", "Feb"],
                          "product": ["A", "B", "A", "A", "B"],
                          "revenue": [10, 20, 15, 5, 30]})
    bar = ChartSpec(title="營收", chart_type="bar", x="month", series="product",
                    y="revenue", aggregation="sum", bar_mode="stack")
    pivot = ChartSpec(title="營收交叉表", chart_type="pivot", x="month", series="product",
                      y="revenue", aggregation="sum")
    charts, _ = execute_plan(frame, AnalysisPlan(goal="各月各產品營收", steps=[], charts=[bar, pivot]))
    assert len(charts[0].figure["data"]) == 2
    assert charts[0].figure["layout"]["barmode"] == "stack"
    assert {(row["month"], row["product"]): row["revenue"] for row in charts[0].table} == {
        ("Jan", "A"): 10, ("Jan", "B"): 20, ("Feb", "A"): 20, ("Feb", "B"): 30}
    assert {row["month"]: (row["A"], row["B"]) for row in charts[1].table} == {
        "Feb": (20, 30), "Jan": (10, 20)}


def test_second_grouping_supports_multiple_line_series() -> None:
    frame = pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb"],
                          "product": ["A", "B", "A", "B"], "revenue": [10, 20, 30, 40]})
    plan = AnalysisPlan(goal="各產品月趨勢", steps=[], charts=[ChartSpec(
        title="趨勢", chart_type="line", x="month", series="product",
        y="revenue", aggregation="sum")])
    charts, _ = execute_plan(frame, plan)
    assert len(charts[0].figure["data"]) == 2
    assert len(charts[0].table) == 4


def test_binary_indicator_cross_distribution_unpivots_and_counts_events() -> None:
    frame = pd.DataFrame({
        "Type": ["L", "L", "M", "M", "M"],
        "TWF": [1, 0, 1, 0, 1],
        "HDF": [0, 1, 0, 1, 1],
        "PWF": [0, 0, 1, 0, 0],
    })
    spec = ChartSpec(title="各產品型號的缺陷類型", chart_type="bar", x="Type",
                     columns=["TWF", "HDF", "PWF"], reshape="binary_indicators",
                     aggregation="sum")
    charts, limitations = execute_plan(frame, AnalysisPlan(goal="交叉分布", steps=[], charts=[spec]))
    values = {(row["Type"], row["indicator"]): row["count"] for row in charts[0].table}
    assert values == {
        ("L", "TWF"): 1, ("L", "HDF"): 1, ("L", "PWF"): 0,
        ("M", "TWF"): 2, ("M", "HDF"): 2, ("M", "PWF"): 1,
    }
    assert charts[0].summary["highest"]["value"] == 2
    assert len(charts[0].figure["data"]) == 3
    assert limitations == ["同一資料列若有多個指標為 1，會分別計入各類型；合計為事件數而非不重複資料列數"]


def test_binary_indicator_cross_distribution_rejects_non_binary_values() -> None:
    frame = pd.DataFrame({"Type": ["L", "M"], "TWF": [0, 2]})
    spec = ChartSpec(title="缺陷", chart_type="bar", x="Type", columns=["TWF"],
                     reshape="binary_indicators", aggregation="sum")
    with pytest.raises(ValueError, match="只包含 0/1"):
        execute_plan(frame, AnalysisPlan(goal="交叉分布", steps=[], charts=[spec]))
