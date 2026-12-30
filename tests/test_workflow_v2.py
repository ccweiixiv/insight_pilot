import math
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.contracts import ContractError
from backend.models import AgentReview, DagIntent, ToolWorkflow
from backend.semantics import validate_semantics
from backend.workflow import (
    apply_tool,
    catalog,
    column_extremes,
    execute_workflow,
    expand_null_checks,
    mark_growth_axes,
    table_summary,
    tidy_tables,
    validate_workflow,
)


def financial_workflow():
    intent = DagIntent.model_validate({
        "goal": "將累計營收轉為單季並比較營收與存貨季增率",
        "requirements": [{
            "id": "q1", "question": "比較季增率", "sources": ["source"],
            "required_columns": ["period", "revenue_ytd", "inventory"],
            "calculation": "同年度累計營收相鄰季相減；Q1保留累計值，再計算相鄰季成長率",
            "time_policy": "季度必須連續，跨年度 Q1 重新起算",
        }],
    })
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "typed", "tool": "cast", "inputs": ["source"], "parameters": {"casts": [
                {"column": "period", "dtype": "date", "output": "period_date", "errors": "error"}
            ]}, "purpose": "把季度文字轉為日期"},
            {"id": "dated", "tool": "date", "inputs": ["typed"], "parameters": {"operations": [
                {"column": "period_date", "operation": "year", "output": "year"},
                {"column": "period_date", "operation": "quarter", "output": "quarter"},
            ]}, "purpose": "擷取年度供累計值年度內重設"},
            {"id": "difference", "tool": "window", "inputs": ["dated"], "parameters": {
                "column": "revenue_ytd", "operation": "diff", "by": ["year"],
                "order_by": "period_date", "output": "revenue_diff",
                "require_consecutive": True, "period_grain": "quarter",
            }, "purpose": "年度內只計算連續季度的累計差額"},
            {"id": "quarterly", "tool": "derive", "inputs": ["difference"], "parameters": {"columns": {
                "revenue": {"op": "case_when", "args": [
                    {"op": "eq", "args": [{"op": "column", "column": "quarter"},
                                             {"op": "literal", "value": 1}]},
                    {"op": "column", "column": "revenue_ytd"},
                    {"op": "column", "column": "revenue_diff"},
                ]}
            }}, "purpose": "只在明確為Q1時保留累計值，其他季使用連續差額"},
            {"id": "revenue_growth", "tool": "window", "inputs": ["quarterly"], "parameters": {
                "column": "revenue", "operation": "growth", "order_by": "period_date",
                "output": "revenue_growth", "require_consecutive": True, "period_grain": "quarter",
            }, "purpose": "計算單季營收季增率"},
            {"id": "inventory_growth", "tool": "window", "inputs": ["revenue_growth"], "parameters": {
                "column": "inventory", "operation": "growth", "order_by": "period_date",
                "output": "inventory_growth", "require_consecutive": True, "period_grain": "quarter",
            }, "purpose": "計算存貨季增率"},
            {"id": "long", "tool": "reshape", "inputs": ["inventory_growth"], "parameters": {
                "operation": "melt", "id_vars": ["period_date"],
                "value_vars": ["revenue_growth", "inventory_growth"],
                "variable": "series", "value": "growth",
            }, "purpose": "把兩種季增率整理為共同圖表結構"},
        ],
        "outputs": [{"source": "long", "requirement_ids": ["q1"], "title": "營收與存貨季增率",
                     "chart_type": "line", "x": "period_date", "y": "growth", "series": "series"}],
        "explanation": "按連續季度計算；營收先於年度內將累計值差分，Q1保留原值。",
    })
    return intent, workflow


def test_window_catalog_defines_growth_as_percent_points():
    window = catalog(2)["window"]
    assert "*100" in window["description"].replace(" ", "")
    operation = window["parameters"]["properties"]["operation"]
    assert "不可再乘以 100" in operation["description"]


def test_window_growth_returns_percent_points_once():
    frame = pd.DataFrame({
        "period": pd.to_datetime(["2025-01-01", "2025-02-01"]),
        "value": [100.0, 110.0],
    })
    result, _ = apply_tool("window", [frame], {
        "column": "value", "operation": "growth", "order_by": "period",
        "output": "growth_percent", "require_consecutive": True,
        "period_grain": "month",
    }, version=2)
    assert math.isnan(result["growth_percent"].iloc[0])
    assert result["growth_percent"].iloc[1] == pytest.approx(10.0)


def test_window_accepts_json_null_for_fixed_first_row_policy():
    frame = pd.DataFrame({
        "period": pd.to_datetime(["2025-01-01", "2025-02-01"]),
        "value": [100.0, 110.0],
    })
    result, _ = apply_tool("window", [frame], {
        "column": "value", "operation": "lag", "order_by": "period",
        "output": "previous", "first": None,
    }, version=2)
    assert math.isnan(result["previous"].iloc[0])
    assert result["previous"].iloc[1] == pytest.approx(100.0)


def test_row_count_ignores_redundant_column_without_becoming_non_null_count():
    frame = pd.DataFrame({"group": ["A", "A"], "value": [1.0, None]})
    result, _ = apply_tool("aggregate", [frame], {
        "by": ["group"],
        "metrics": [
            {"column": "value", "operation": "row_count", "output": "rows"},
            {"column": "value", "operation": "count", "output": "non_null"},
        ],
    }, version=2)
    assert result[["rows", "non_null"]].to_dict("records") == [
        {"rows": 2, "non_null": 1}
    ]


def test_catalog_explains_case_when_shape_and_assert_missing_policy():
    tools = catalog(2)
    assert "condition,value,...,else" in tools["derive"]["description"]
    assert "缺值政策要求保留資料列" in tools["assert"]["description"]


def test_step_summary_keeps_raw_rows_private_but_reports_shape():
    frame = pd.DataFrame({"period": ["2025Q1"], "value": [124300]})
    summary = table_summary(frame, show_rows=False)
    assert summary["rows"] == 1
    assert [column["name"] for column in summary["columns"]] == ["period", "value"]
    assert "sample" not in summary


def test_union_semantics_combines_both_sources_lineage():
    north = pd.DataFrame({"north::region": ["北部"], "north::amount": [300.0]})
    south = pd.DataFrame({"south::region": ["南部"], "south::amount": [900.0]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "north_project", "tool": "project", "inputs": ["north"],
             "parameters": {"columns": ["north::region", "north::amount"],
                            "rename": {"north::region": "region", "north::amount": "amount"}},
             "purpose": "統一北區欄名"},
            {"id": "south_project", "tool": "project", "inputs": ["south"],
             "parameters": {"columns": ["south::region", "south::amount"],
                            "rename": {"south::region": "region", "south::amount": "amount"}},
             "purpose": "統一南區欄名"},
            {"id": "combined", "tool": "union", "inputs": ["north_project", "south_project"],
             "parameters": {"columns": ["region", "amount"]}, "purpose": "合併兩區"},
            {"id": "totals", "tool": "aggregate", "inputs": ["combined"],
             "parameters": {"by": ["region"], "metrics": [
                 {"column": "amount", "operation": "sum", "output": "total_amount"}
             ]}, "purpose": "依區域加總"},
        ],
        "outputs": [{"source": "totals", "requirement_ids": ["q1"], "title": "各區總額",
                     "chart_type": "table", "x": "region"}],
        "explanation": "統一欄名後合併並加總。",
    })
    schemas = validate_semantics(workflow, {"north": north, "south": south})
    assert set(schemas["totals"]["fields"]["region"]["origins"]) == {
        "north::region", "south::region"
    }
    assert set(schemas["totals"]["fields"]["total_amount"]["origins"]) == {
        "north::amount", "south::amount"
    }


def test_v2_reshape_tracks_expansion_and_rejects_inflated_denominator():
    frame = pd.DataFrame({"group": ["A", "A"], "e1": [1, 0], "e2": [0, 1]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "long", "tool": "reshape", "inputs": ["source"], "parameters": {
                "operation": "melt", "id_vars": ["group"], "value_vars": ["e1", "e2"],
                "variable": "event", "value": "active",
            }, "purpose": "展開兩個事件"},
            {"id": "total", "tool": "aggregate", "inputs": ["long"], "parameters": {
                "by": ["group"], "metrics": [
                    {"operation": "row_count", "output": "n"},
                    {"column": "active", "operation": "sum", "output": "events"},
                ],
            }, "purpose": "計算展開後的錯誤分母"},
            {"id": "rate", "tool": "derive", "inputs": ["total"], "parameters": {
                "columns": {"rate": {"op": "divide", "args": [
                    {"op": "column", "column": "events"},
                    {"op": "column", "column": "n"},
                ]}},
            }, "purpose": "以展開列數當分母"},
        ],
        "outputs": [{"source": "rate", "requirement_ids": ["q1"], "title": "錯誤事件率",
                     "chart_type": "bar", "x": "group", "y": "rate"}],
        "explanation": "此計畫刻意使用被展開的列數。",
    })
    with pytest.raises(ContractError) as error:
        validate_semantics(workflow, {"source": frame})
    assert error.value.code == "expanded_denominator"


def test_v2_reshape_rejects_pooled_correlation_and_preserves_lineage():
    frame = pd.DataFrame({"id": [1, 2], "e1": [1.0, 0.0], "e2": [0.0, None]})
    long = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "long", "tool": "reshape", "inputs": ["source"], "parameters": {
            "operation": "melt", "id_vars": ["id"], "value_vars": ["e1", "e2"],
            "variable": "event", "value": "active",
        }, "purpose": "展開事件"}],
        "outputs": [{"source": "long", "requirement_ids": ["q1"], "title": "事件",
                     "chart_type": "table", "x": "id"}],
        "explanation": "轉為長表。",
    })
    schemas = validate_semantics(long, {"source": frame})
    assert schemas["long"]["expanded"] == {
        "event": {"value": "active", "multiple": True},
    }
    assert set(schemas["long"]["fields"]["active"]["origins"]) == {"e1", "e2"}
    assert schemas["long"]["fields"]["active"]["nullable"] is True

    pooled = long.model_copy(deep=True)
    pooled.steps.append(ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "corr", "tool": "correlation", "inputs": ["long"],
                   "parameters": {"columns": ["id", "active"]}, "purpose": "混合事件相關"}],
        "outputs": [{"source": "corr", "requirement_ids": ["q1"], "title": "相關",
                     "chart_type": "pivot", "x": "variable_x", "y": "correlation",
                     "series": "variable_y"}], "explanation": "混合事件。",
    }).steps[0])
    pooled.outputs[0].source = "corr"
    pooled.outputs[0].chart_type = "pivot"
    pooled.outputs[0].x = "variable_x"
    pooled.outputs[0].y = "correlation"
    pooled.outputs[0].series = "variable_y"
    with pytest.raises(ContractError) as error:
        validate_semantics(pooled, {"source": frame})
    assert error.value.code == "pooled_events"


def test_project_cannot_erase_reshape_expansion_lineage():
    frame = pd.DataFrame({"group": ["A", "A"], "e1": [1, 0], "e2": [0, 1]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "long", "tool": "reshape", "inputs": ["source"], "parameters": {
                "operation": "melt", "id_vars": ["group"], "value_vars": ["e1", "e2"],
                "variable": "event", "value": "active",
            }, "purpose": "展開事件"},
            {"id": "hidden", "tool": "project", "inputs": ["long"], "parameters": {
                "columns": ["group", "active"], "rename": {"active": "value"},
            }, "purpose": "移除事件名稱"},
            {"id": "counts", "tool": "aggregate", "inputs": ["hidden"], "parameters": {
                "by": ["group"], "metrics": [{"operation": "row_count", "output": "n"}],
            }, "purpose": "計算列數"},
        ],
        "outputs": [{"source": "counts", "requirement_ids": ["q1"], "title": "列數",
                     "chart_type": "bar", "x": "group", "y": "n"}],
        "explanation": "移除 selector 後仍須保留展開血緣。",
    })
    schemas = validate_semantics(workflow, {"source": frame})
    assert schemas["hidden"]["expanded"] == {
        "__expanded__event": {"value": "value", "multiple": True},
    }
    assert schemas["counts"]["fields"]["n"]["expanded_count"] is True


def test_reshape_and_project_preserve_aggregated_grain_and_renames():
    frame = pd.DataFrame({"group": ["A", "A", "B"],
                          "revenue": [10.0, 20.0, 30.0], "cost": [3.0, 4.0, 8.0]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "summary", "tool": "aggregate", "inputs": ["source"], "parameters": {
                "by": ["group"], "metrics": [
                    {"column": "revenue", "operation": "mean", "output": "mean_revenue"},
                    {"column": "cost", "operation": "mean", "output": "mean_cost"},
                ],
            }, "purpose": "依群組彙總"},
            {"id": "long", "tool": "reshape", "inputs": ["summary"], "parameters": {
                "operation": "melt", "id_vars": ["group"],
                "value_vars": ["mean_revenue", "mean_cost"],
                "variable": "metric", "value": "amount",
            }, "purpose": "將指標轉長表"},
            {"id": "named", "tool": "project", "inputs": ["long"], "parameters": {
                "columns": ["group", "metric", "amount"],
                "rename": {"metric": "series", "amount": "mean_amount"},
            }, "purpose": "重新命名呈現欄位"},
        ],
        "outputs": [{"source": "named", "requirement_ids": ["q1"], "title": "平均值",
                     "chart_type": "bar", "x": "group", "y": "mean_amount",
                     "series": "series"}],
        "explanation": "先按群組彙總，再轉為長表。",
    })
    schemas = validate_semantics(workflow, {"source": frame})
    assert schemas["long"]["grain"] == ["group", "metric"]
    assert schemas["named"]["grain"] == ["group", "series"]
    assert schemas["named"]["expanded"] == {
        "series": {"value": "mean_amount", "multiple": True},
    }
    assert set(schemas["named"]["fields"]["mean_amount"]["origins"]) == {
        "revenue", "cost",
    }


def test_full_join_always_keeps_null_keys_unmatched_without_extra_parameter():
    actual = pd.DataFrame({"sku": ["A", None], "actual_qty": [10.0, 30.0]})
    target = pd.DataFrame({"target_sku": ["A", None], "target_qty": [12.0, 99.0]})
    joined, notes = apply_tool("join", [actual, target], {
        "left_on": ["sku"], "right_on": ["target_sku"],
        "how": "full", "cardinality": "one_to_one",
    }, version=2)
    null_rows = joined[joined["sku"].isna() & joined["target_sku"].isna()]
    assert len(null_rows) == 2
    assert any("空關聯鍵不互相匹配" in note for note in notes)


def test_union_all_null_column_adopts_compatible_numeric_type():
    numeric = pd.DataFrame({"value": [1.0, 2.0]})
    missing = pd.DataFrame({"value": [None]})
    combined, _ = apply_tool(
        "union", [numeric, missing], {"columns": ["value"]}, version=2
    )
    assert combined["value"].tolist()[:2] == [1.0, 2.0]
    assert pd.isna(combined["value"].iloc[2])


def test_filter_null_comparison_matches_explicit_null_semantics():
    frame = pd.DataFrame({"sku": ["A", None]})
    nonnull, _ = apply_tool("filter", [frame], {"condition": {
        "op": "ne", "args": [
            {"op": "column", "column": "sku"}, {"op": "literal", "value": None}
        ]
    }}, version=2)
    assert nonnull["sku"].tolist() == ["A"]


def test_starts_with_distinguishes_prefix_from_contains():
    frame = pd.DataFrame({"invoice": ["C100", "10C0", "1000"]})
    matched, _ = apply_tool("filter", [frame], {"condition": {
        "op": "starts_with", "args": [
            {"op": "column", "column": "invoice"}, {"op": "literal", "value": "C"}
        ]
    }}, version=2)
    assert matched["invoice"].tolist() == ["C100"]


def test_cast_accepts_common_year_month_alias():
    frame = pd.DataFrame({"month": ["2025-12", "2026-01"]})
    converted, _ = apply_tool("cast", [frame], {"casts": [{
        "column": "month", "dtype": "date", "output": "month_date",
        "format": "YYYY-MM", "errors": "error",
    }]}, version=2)
    assert converted["month_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-12-01", "2026-01-01"
    ]


def test_semantics_propagates_single_monetary_unit_and_window_nullability():
    frame = pd.DataFrame({"country": ["A", "B"], "quantity": [2, 3], "price": [4.0, 5.0]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "amount", "tool": "derive", "inputs": ["source"], "parameters": {
                "columns": {"line_amount": {"op": "multiply", "args": [
                    {"op": "column", "column": "quantity"},
                    {"op": "column", "column": "price"},
                ]}}
            }, "purpose": "數量乘單價"},
            {"id": "totals", "tool": "aggregate", "inputs": ["amount"], "parameters": {
                "by": ["country"], "metrics": [
                    {"column": "line_amount", "operation": "sum", "output": "revenue"}
                ]
            }, "purpose": "加總營收"},
        ],
        "outputs": [{"source": "totals", "requirement_ids": ["q1"], "title": "營收",
                     "chart_type": "table", "x": "country"}],
        "explanation": "數量為無因次乘數，保留單價的 GBP 單位。",
    })
    profile = SimpleNamespace(columns=[
        SimpleNamespace(name="country", unit=""), SimpleNamespace(name="quantity", unit=""),
        SimpleNamespace(name="price", unit="GBP"),
    ])
    schemas = validate_semantics(workflow, {"source": frame}, {"source": profile})
    assert schemas["amount"]["fields"]["line_amount"]["units"] == ["GBP"]
    assert schemas["totals"]["fields"]["revenue"]["units"] == ["GBP"]

    financial_frame = pd.DataFrame({
        "period": ["2024Q1", "2024Q2"], "revenue_ytd": [10.0, 25.0], "inventory": [3.0, 4.0]
    })
    _, financial = financial_workflow()
    financial_schemas = validate_semantics(financial, {"source": financial_frame})
    assert financial_schemas["difference"]["fields"]["revenue_diff"]["nullable"] is True
    assert financial_schemas["quarterly"]["fields"]["revenue"]["nullable"] is True


def test_bin_preserves_missing_rows_and_catalog_requires_explicit_filter():
    frame = pd.DataFrame({"score": [20.0, None]})
    binned, notes = apply_tool("bin", [frame], {
        "column": "score", "output": "score_band", "method": "fixed", "edges": [0, 50, 101]
    }, version=2)
    assert len(binned) == 2
    assert pd.isna(binned["score_band"].iloc[1])
    assert any("缺值保留為空" in note for note in notes)
    assert "另用 filter" in catalog(version=2)["bin"]["description"]


def test_v2_financial_dag_converts_ytd_and_has_no_per_step_model_review():
    frame = pd.DataFrame({
        "period": ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"],
        "revenue_ytd": [86.2, 181.8, 285.4, 393.5, 111.0, 236.0],
        "inventory": [50.0, 55.0, 53.0, 60.0, 63.0, 66.0],
    }).iloc[::-1].reset_index(drop=True)  # 輸入倒序也必須依期間排序
    intent, workflow = financial_workflow()
    validate_workflow(workflow, list(frame.columns), intent)

    current = frame
    for step in workflow.steps[:4]:
        current, _ = apply_tool(step.tool, [current], step.parameters, version=2)
    assert current["revenue"].tolist() == pytest.approx([86.2, 95.6, 103.6, 108.1, 111.0, 125.0])

    final_calls = []

    def must_not_review_steps(*_args):
        raise AssertionError("v2 不得逐步呼叫模型")

    def review_final(outputs, previous):
        final_calls.append((outputs, previous))
        return AgentReview(approved=True, reason="最終輸出符合計畫")

    charts, _, report = execute_workflow(
        frame, workflow, must_not_review_steps, final_review=review_final,
    )
    assert len(charts) == 1
    assert len(final_calls) == 1
    assert all(item.review is None for item in report if item.step_id != "__final_review__")


def test_final_review_sees_first_output_rows_but_steps_stay_private(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.workflow.DATA_DIR", tmp_path)
    frame = pd.DataFrame({
        "dept": [f"部門{i}" for i in range(10)], "budget": [100.0, 0.0] + [50.0] * 8, "spent": [25.0] * 10,
    })
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "usage", "tool": "derive", "inputs": ["source"], "parameters": {"columns": {
                "usage": {"op": "divide", "args": [{"op": "column", "column": "spent"},
                                                   {"op": "column", "column": "budget"}]}}},
             "purpose": "支出除以預算"},
        ],
        "outputs": [{"source": "usage", "title": "使用率", "chart_type": "table", "x": "dept",
                     "requirement_ids": ["q1"]}],
        "explanation": "列出各部門使用率",
    })
    seen = []

    def review_final(outputs, previous):
        seen.append((outputs, previous))
        return AgentReview(approved=True, reason="符合")

    execute_workflow(frame, workflow, final_review=review_final)
    outputs, previous = seen[0]
    result = outputs[0]["result"]
    assert result["rows"] == 10
    assert [row["dept"] for row in result["sample"]] == [f"部門{i}" for i in range(8)]
    assert result["sample"][1]["usage"] is None
    # The review is told which extremes the answer step gets, but not their rows.
    assert result["extremes_given_to_answer"] == ["budget", "spent", "usage"]
    assert "部門9" not in str(outputs)
    assert "sample" not in previous[0]["summary"]
    assert "sample" not in previous[0]["summary"]["inputs"]["source"]


def test_column_extremes_find_rows_outside_the_sample_and_count_ties():
    frame = pd.DataFrame({"shelf": [f"S{i}" for i in range(12)], "qty": [5.0] * 8 + [9.0, 1.0, 9.0, None],
                          "empty": [None] * 12, "flag": [True] * 12})
    columns = column_extremes(frame.astype({"empty": float}))["columns"]
    assert [entry["column"] for entry in columns] == ["qty"]
    assert columns[0]["highest"]["row_count"] == 2
    assert [row["shelf"] for row in columns[0]["highest"]["rows"]] == ["S8", "S10"]
    assert [row["shelf"] for row in columns[0]["lowest"]["rows"]] == ["S9"]
    many = column_extremes(pd.DataFrame({"a": [1.0] * 9} | {f"c{i}": range(9) for i in range(11)}))
    assert len(many["columns"][0]["highest"]["rows"]) == 3 and many["columns"][0]["highest"]["row_count"] == 9
    assert len(many["columns"]) == 10 and many["not_computed"] == ["c9", "c10"]


@pytest.mark.parametrize(("rows", "expected"), [(1, False), (2, True), (9, True)])
def test_outputs_with_rows_to_compare_carry_extremes(monkeypatch, tmp_path, rows, expected):
    monkeypatch.setattr("backend.workflow.DATA_DIR", tmp_path)
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "ordered", "tool": "sort", "inputs": ["source"],
                   "parameters": {"by": ["month"], "ascending": True}, "purpose": "依月份排序"}],
        "outputs": [{"source": "ordered", "title": "每月", "chart_type": "table", "x": "month",
                     "requirement_ids": ["q1"]}],
        "explanation": "列出每月數值",
    })
    frame = pd.DataFrame({"month": range(rows), "value": range(rows)})
    charts, _, _ = execute_workflow(frame, workflow)
    assert ("extremes" in charts[0].summary) is expected


def test_growth_axis_is_marked_percent_through_melt_and_rename():
    _, workflow = financial_workflow()
    assert workflow.outputs[0].percent is False
    assert mark_growth_axes(workflow).outputs[0].percent is True
    step = {"id": "renamed", "tool": "project", "inputs": ["long"], "purpose": "改名",
            "parameters": {"columns": ["period_date", "series", "growth"], "rename": {"growth": "季增率"}}}
    data = workflow.model_dump()
    data["steps"].append(step)
    data["outputs"][0].update(source="renamed", y="季增率")
    assert mark_growth_axes(ToolWorkflow.model_validate(data)).outputs[0].percent is True


@pytest.mark.parametrize("change", ["amount", "mixed melt", "divided", "table"])
def test_only_a_growth_axis_is_marked_percent(change):
    data = financial_workflow()[1].model_dump()
    chart = data["outputs"][0]
    if change == "amount":
        chart.update(source="inventory_growth", y="revenue", series=None)
    elif change == "mixed melt":
        data["steps"][-1]["parameters"]["value_vars"] = ["revenue_growth", "revenue"]
    elif change == "divided":  # A growth column turned back into a fraction is no longer percent points.
        data["steps"].append({"id": "fraction", "tool": "derive", "inputs": ["long"], "purpose": "轉為小數",
                              "parameters": {"columns": {"growth_fraction": {"op": "divide", "args": [
                                  {"op": "column", "column": "growth"}, {"op": "literal", "value": 100}]}}}})
        chart.update(source="fraction", y="growth_fraction")
    else:
        chart["chart_type"] = "table"
    assert mark_growth_axes(ToolWorkflow.model_validate(data)).outputs[0].percent is False


def monthly_plan(named, **chart):
    intent = DagIntent.model_validate({"goal": "每月合計", "requirements": [{
        "id": "q1", "question": "每月合計", "calculation": "依月份加總", "output_columns": named}]})
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "typed", "tool": "cast", "inputs": ["source"], "purpose": "轉為日期", "parameters": {
                "casts": [{"column": "month", "dtype": "date", "output": "month_date", "errors": "error"}]}},
            {"id": "totals", "tool": "aggregate", "inputs": ["typed"], "purpose": "加總", "parameters": {
                "by": ["month_date"], "metrics": [
                    {"column": "visitors", "operation": "sum", "output": "total"},
                    {"column": "visitors", "operation": "row_count", "output": "rows_used"}]}},
            {"id": "named", "tool": "cast", "inputs": ["totals"], "purpose": "寫成 YYYY-MM", "parameters": {
                "casts": [{"column": "month_date", "dtype": "text", "output": "month", "format": "YYYY-MM",
                           "errors": "error"}]}},
        ],
        "outputs": [{"source": "named", "requirement_ids": ["q1"], "title": "每月", "chart_type": "table",
                     "x": "month", **chart}, {"source": "named", "requirement_ids": ["q1"], "title": "再一次",
                     "chart_type": "table", "x": "month", **chart}],
        "explanation": "依月份加總",
    })
    frame = pd.DataFrame({"month": ["2025-01", "2025-01", "2025-02"], "visitors": [1.0, 2.0, 4.0]})
    schemas = validate_semantics(workflow, {"source": frame})
    return frame, intent, workflow, tidy_tables(workflow, intent, schemas)


def test_a_date_copy_of_a_named_column_leaves_the_table(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.workflow.DATA_DIR", tmp_path)
    frame, intent, _, trimmed = monthly_plan(["month", "total"])
    validate_workflow(trimmed, list(frame.columns), intent)
    charts, _, _ = execute_workflow(frame, trimmed)
    # An extra column that is not a date copy may matter to the answer, so it stays.
    assert [list(chart.table[0]) for chart in charts] == [["month", "total", "rows_used"]] * 2
    assert [row["total"] for row in charts[0].table] == [3, 4]
    assert len(trimmed.steps) == 4


@pytest.mark.parametrize(("named", "chart"), [
    ([], {}), (["month_date", "total", "month"], {}), (["total"], {}), (["total", "month"], {"x": "month_date"}),
    (["month", "total"], {"chart_type": "line", "y": "total"}),
])
def test_other_tables_keep_their_date_columns(named, chart):
    _, _, workflow, trimmed = monthly_plan(named, **chart)
    assert trimmed == workflow


def cast(name, source, column, dtype, output, form=None):
    return {"id": name, "tool": "cast", "inputs": [source], "purpose": "轉型", "parameters": {
        "casts": [{"column": column, "dtype": dtype, "output": output, "format": form, "errors": "error"}]}}


def rename(source, columns, **names):
    return {"id": "shown", "tool": "project", "inputs": [source], "purpose": "命名",
            "parameters": {"columns": columns, "rename": names}}


def shown(monkeypatch, tmp_path, steps, named=(), chart="table"):
    monkeypatch.setattr("backend.workflow.DATA_DIR", tmp_path)
    frame = pd.DataFrame({"month": ["2025-02", "2025-01"], "day": ["2025/02/03", "2025/01/04"],
                          "quarter": ["2025Q1", "2024Q4"], "total": [4.0, 3.0]})
    intent = DagIntent.model_validate({"goal": "合計", "requirements": [{
        "id": "q1", "question": "合計", "calculation": "加總", "output_columns": list(named)}]})
    workflow = ToolWorkflow.model_validate({"workflow_version": 2, "steps": steps, "explanation": "說明", "outputs": [{
        "source": steps[-1]["id"], "requirement_ids": ["q1"], "title": "表", "chart_type": chart,
        "x": "month", "y": "total"}]})
    tidied = tidy_tables(workflow, intent, validate_semantics(workflow, {"source": frame}))
    validate_workflow(tidied, list(frame.columns), intent)
    validate_semantics(tidied, {"source": frame})
    charts, _, _ = execute_workflow(frame, tidied)
    return workflow, tidied, charts[0].table


def test_a_month_is_not_shown_as_midnight_on_the_first(monkeypatch, tmp_path):
    steps = [cast("typed", "source", "month", "date", "month_date", "YYYY-MM"),
             {"id": "sorted", "tool": "sort", "inputs": ["typed"], "purpose": "排序", "parameters": {"by": ["month_date"]}},
             rename("sorted", ["total", "month_date"], month_date="month")]
    _, _, table = shown(monkeypatch, tmp_path, steps, ["month", "total"])
    assert [list(row.items()) for row in table] == [[("month", "2025-01"), ("total", 3)], [("month", "2025-02"), ("total", 4)]]


def test_dates_bucketed_by_month_and_quarters_keep_to_what_is_known(monkeypatch, tmp_path):
    bucket = {"id": "bucket", "tool": "date", "inputs": ["typed"], "purpose": "月份", "parameters": {"operations": [
        {"column": "date", "operation": "bucket", "output": "month_date", "grain": "month"}]}}
    totals = {"id": "totals", "tool": "aggregate", "inputs": ["bucket"], "purpose": "加總", "parameters": {
        "by": ["month_date"], "metrics": [{"column": "total", "operation": "sum", "output": "sum"}]}}
    steps = [cast("typed", "source", "day", "date", "date", "YYYY/MM/DD"), bucket, totals,
             rename("totals", ["month_date", "sum"], month_date="month", sum="total")]
    assert [row["month"] for row in shown(monkeypatch, tmp_path, steps)[2]] == ["2025-01", "2025-02"]
    steps = [cast("typed", "source", "quarter", "date", "start", "YYYYQn"),
             rename("typed", ["start", "total"], start="month")]
    assert [row["month"] for row in shown(monkeypatch, tmp_path, steps)[2]] == ["2025Q1", "2024Q4"]


def test_real_days_and_charts_are_left_alone(monkeypatch, tmp_path):
    steps = [cast("typed", "source", "day", "date", "date", "YYYY/MM/DD"),
             rename("typed", ["date", "total"], date="month")]
    workflow, tidied, _ = shown(monkeypatch, tmp_path, steps, ["month", "total"])
    assert tidied == workflow
    steps = [cast("typed", "source", "month", "date", "date", "YYYY-MM"),
             rename("typed", ["date", "total"], date="month")]
    workflow, tidied, _ = shown(monkeypatch, tmp_path, steps, ["total", "month"], chart="line")
    assert tidied == workflow


def test_v2_window_does_not_difference_across_missing_quarter():
    frame = pd.DataFrame({
        "period_date": pd.to_datetime(["2024-01-01", "2024-07-01"]),
        "year": [2024, 2024], "revenue_ytd": [86.2, 285.4],
    })
    result, _ = apply_tool("window", [frame], {
        "column": "revenue_ytd", "operation": "diff", "by": ["year"],
        "order_by": "period_date", "output": "revenue",
        "require_consecutive": True, "period_grain": "quarter",
    }, version=2)
    assert math.isnan(result.loc[0, "revenue"])
    assert math.isnan(result.loc[1, "revenue"])


def test_equivalent_lag_and_diff_dags_produce_same_standalone_revenue():
    frame = pd.DataFrame({
        "period": ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"],
        "revenue_ytd": [86.2, 181.8, 285.4, 393.5, 111.0, 236.0],
        "inventory": [1, 1, 1, 1, 1, 1],
    })
    _, planned = financial_workflow()
    difference = frame
    for step in planned.steps[:4]:
        difference, _ = apply_tool(step.tool, [difference], step.parameters, version=2)

    alternative = frame
    for tool, parameters in [
        ("cast", {"casts": [{"column": "period", "dtype": "date", "output": "period_date"}]}),
        ("date", {"operations": [
            {"column": "period_date", "operation": "year", "output": "year"},
            {"column": "period_date", "operation": "quarter", "output": "quarter"},
        ]}),
        ("window", {"column": "revenue_ytd", "operation": "lag", "by": ["year"],
                    "order_by": "period_date", "output": "prior_ytd",
                    "require_consecutive": True, "period_grain": "quarter"}),
        ("derive", {"columns": {"revenue": {"op": "case_when", "args": [
            {"op": "eq", "args": [{"op": "column", "column": "quarter"},
                                     {"op": "literal", "value": 1}]},
            {"op": "column", "column": "revenue_ytd"},
            {"op": "subtract", "args": [{"op": "column", "column": "revenue_ytd"},
                                           {"op": "column", "column": "prior_ytd"}]},
        ]}}}),
    ]:
        alternative, _ = apply_tool(tool, [alternative], parameters, version=2)
    assert alternative["revenue"].tolist() == pytest.approx(difference["revenue"].tolist())


def test_v2_cast_reports_partial_failures_and_rejects_total_failure():
    partial, notes = apply_tool("cast", [pd.DataFrame({"value": ["1", "bad", None]})], {
        "casts": [{"column": "value", "dtype": "number", "output": "number", "errors": "null"}],
    }, version=2)
    assert partial["number"].tolist()[0] == 1
    assert partial["number"].isna().sum() == 2
    assert "1 筆" in notes[0]

    try:
        apply_tool("cast", [pd.DataFrame({"value": ["bad"]})], {
            "casts": [{"column": "value", "dtype": "number", "output": "number", "errors": "null"}],
        }, version=2)
    except ValueError as exc:
        assert "全部非空值" in str(exc)
    else:
        raise AssertionError("全部轉換失敗必須停止")


def test_v2_ambiguous_dates_require_format_and_date_supports_shift_distance():
    with pytest.raises(ValueError, match="歧義"):
        apply_tool("cast", [pd.DataFrame({"date": ["01/02/2025"]})], {
            "casts": [{"column": "date", "dtype": "date", "output": "parsed", "errors": "null"}],
        }, version=2)
    parsed, _ = apply_tool("cast", [pd.DataFrame({"date": ["01/02/2025"]})], {
        "casts": [{"column": "date", "dtype": "date", "output": "parsed",
                   "format": "%d/%m/%Y", "errors": "error"}],
    }, version=2)
    shifted, _ = apply_tool("date", [parsed], {"operations": [
        {"column": "parsed", "operation": "shift", "grain": "quarter", "periods": 1, "output": "next"},
        {"column": "parsed", "other_column": "parsed", "operation": "distance",
         "grain": "month", "output": "distance"},
    ]}, version=2)
    assert shifted.loc[0, "next"] == pd.Timestamp("2025-05-01")
    assert shifted.loc[0, "distance"] == 0

    quarters, _ = apply_tool("cast", [pd.DataFrame({"period": ["2024Q4", "bad"]})], {
        "casts": [{"column": "period", "dtype": "date", "output": "quarter_date",
                   "format": "YYYYQn", "errors": "null"}],
    }, version=2)
    assert quarters.loc[0, "quarter_date"] == pd.Timestamp("2024-10-01")
    assert pd.isna(quarters.loc[1, "quarter_date"])


def test_v2_variadic_boolean_and_case_when_match_natural_planner_output():
    frame = pd.DataFrame({"unit": ["億元", "元", "未知"], "amount": [2.0, 3.0, 4.0]})
    result, _ = apply_tool("derive", [frame], {"columns": {
        "normalized": {"op": "case_when", "args": [
            {"op": "eq", "args": [{"op": "column", "column": "unit"},
                                     {"op": "literal", "value": "億元"}]},
            {"op": "multiply", "args": [{"op": "column", "column": "amount"},
                                           {"op": "literal", "value": 100_000_000}]},
            {"op": "eq", "args": [{"op": "column", "column": "unit"},
                                     {"op": "literal", "value": "元"}]},
            {"op": "column", "column": "amount"},
            {"op": "literal", "value": None},
        ]},
        "invalid": {"op": "or", "args": [
            {"op": "is_null", "args": [{"op": "column", "column": "unit"}]},
            {"op": "eq", "args": [{"op": "column", "column": "unit"},
                                     {"op": "literal", "value": "未知"}]},
            {"op": "eq", "args": [{"op": "column", "column": "amount"},
                                     {"op": "literal", "value": 0}]},
        ]},
    }}, version=2)
    assert result["normalized"].iloc[:2].tolist() == [200_000_000, 3]
    assert pd.isna(result["normalized"].iloc[2])
    assert result["invalid"].tolist() == [False, False, True]


def test_v2_concat_builds_composite_series_and_assert_reuses_columns():
    frame = pd.DataFrame({
        "item": ["營業收入", "營業收入"], "year": [2025, 2026],
        "period": pd.to_datetime(["2025-10-01", "2026-01-01"]),
    })
    result, _ = apply_tool("derive", [frame], {"columns": {
        "item_year": {"op": "concat", "args": [
            {"op": "column", "column": "item"},
            {"op": "literal", "value": "｜"},
            {"op": "column", "column": "year"},
        ]},
    }}, version=2)
    assert result["item_year"].tolist() == ["營業收入｜2025", "營業收入｜2026"]

    intent = DagIntent.model_validate({
        "goal": "按年度呈現累計趨勢", "requirements": [{
            "id": "trend", "question": "按年度呈現累計趨勢", "sources": ["source"],
            "required_columns": ["item", "year", "period"], "calculation": "同項目按年度分線",
        }],
    })
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "checks", "tool": "assert", "inputs": ["source"], "parameters": {
                "unique": [["item", "period"]], "non_null": ["item", "period"],
                "consecutive": [{"column": "period", "by": ["item"], "grain": "quarter"}],
            }, "purpose": "同一欄位可接受多種獨立核對"},
            {"id": "series", "tool": "derive", "inputs": ["checks"], "parameters": {"columns": {
                "item_year": {"op": "concat", "args": [
                    {"op": "column", "column": "item"}, {"op": "literal", "value": "｜"},
                    {"op": "column", "column": "year"},
                ]},
            }}, "purpose": "建立項目與年度的複合系列"},
        ],
        "outputs": [{"source": "series", "requirement_ids": ["trend"], "title": "累計趨勢",
                     "chart_type": "line", "x": "period", "y": "year", "series": "item_year"}],
        "explanation": "以項目及年度分線，避免跨年度連線。",
    })
    validate_workflow(workflow, list(frame.columns), intent)
    from backend.semantics import validate_semantics
    schemas = validate_semantics(workflow, {"source": frame})
    assert schemas["series"]["fields"]["item_year"]["type"] == "text"


def test_v2_numeric_case_when_with_null_remains_numeric_and_table_needs_no_y(tmp_path, monkeypatch):
    frame = pd.DataFrame({"period": ["2024Q1", "2024Q2"], "amount": [10.0, 12.0]})
    intent = DagIntent.model_validate({
        "goal": "顯示數值表", "requirements": [{
            "id": "table", "question": "顯示數值表", "sources": ["source"],
            "required_columns": ["period", "amount"], "calculation": "保留數值大於 10 的金額",
        }],
    })
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{
            "id": "nullable", "tool": "derive", "inputs": ["source"],
            "parameters": {"columns": {"value": {"op": "case_when", "args": [
                {"op": "gt", "args": [{"op": "column", "column": "amount"},
                                          {"op": "literal", "value": 10}]},
                {"op": "column", "column": "amount"}, {"op": "literal", "value": None},
            ]}}}, "purpose": "建立可空數值欄位",
        }],
        "outputs": [{"source": "nullable", "requirement_ids": ["table"],
                     "title": "數值表", "chart_type": "table", "x": "period"}],
        "explanation": "保留所有欄位。",
    })
    validate_workflow(workflow, list(frame.columns), intent)
    from backend.semantics import validate_semantics
    schemas = validate_semantics(workflow, {"source": frame})
    assert schemas["nullable"]["fields"]["value"]["type"] == "number"

    monkeypatch.setattr("backend.workflow.DATA_DIR", tmp_path)
    charts, _, _ = execute_workflow(frame, workflow)
    assert charts[0].figure["data"][0]["type"] == "table"


def test_v2_full_join_preserves_null_keys_without_matching_them():
    left = pd.DataFrame({"key": [1.0, None], "left_value": ["a", "left-null"]})
    right = pd.DataFrame({"key": [1.0, None], "right_value": ["b", "right-null"]})
    result, notes = apply_tool("join", [left, right], {
        "on": ["key"], "how": "full", "cardinality": "one_to_one",
    }, version=2)
    null_rows = result[result["key"].isna()]
    assert len(null_rows) == 2
    assert set(null_rows["left_value"].dropna()) == {"left-null"}
    assert set(null_rows["right_value"].dropna()) == {"right-null"}
    assert "空關聯鍵不互相匹配" in notes[0]


def test_multi_source_table_header_shows_file_names_not_source_handles():
    orders, customers = "data_orders01", "data_customers01"
    frames = {
        orders: pd.DataFrame({f"{orders}::customer_id": ["C1", "C2"], f"{orders}::amount": [10.0, 20.0]}),
        customers: pd.DataFrame({f"{customers}::id": ["C1", "C2"], f"{customers}::region": ["North", "South"]}),
    }
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "combined", "tool": "join", "inputs": [orders, customers],
             "parameters": {"left_on": [f"{orders}::customer_id"], "right_on": [f"{customers}::id"],
                            "how": "left", "cardinality": "many_to_one"}, "purpose": "join"},
            {"id": "totals", "tool": "aggregate", "inputs": ["combined"],
             "parameters": {"by": [f"{customers}::region"],
                            "metrics": [{"column": f"{orders}::amount", "operation": "sum", "output": "revenue"}]},
             "purpose": "sum"}],
        "outputs": [{"source": "totals", "requirement_ids": ["r"], "title": "Revenue", "chart_type": "table",
                     "x": f"{customers}::region"}],
        "explanation": "join then sum",
    })
    charts, _, _ = execute_workflow(frames, workflow, source_labels={orders: "orders.csv", customers: "customers.csv"})
    header = charts[0].figure["data"][0]["header"]["values"]
    assert header == ["customers.csv · region", "revenue"]
    # The exported table keeps the stable qualified name.
    assert f"{customers}::region" in charts[0].table[0]


def _column(name):
    return {"op": "column", "column": name}


def _fill(name, constant=0):
    return {"op": "coalesce", "args": [_column(name), {"op": "literal", "value": constant}]}


def _single_step(tool, parameters):
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "only", "tool": tool, "inputs": ["source"], "parameters": parameters, "purpose": "p"}],
        "outputs": [{"source": "only", "requirement_ids": ["q1"], "title": "t", "chart_type": "table", "x": "team"}],
        "explanation": "e",
    })
    intent = DagIntent.model_validate({"goal": "g", "requirements": [{
        "id": "q1", "question": "q", "sources": ["source"], "required_columns": ["team"], "calculation": "c"}]})
    return workflow, intent


def test_short_null_check_is_written_in_full():
    condition = {"op": "and", "args": [{"op": "not", "args": [{"op": "is_null", "column": "hits"}]},
                                       {"op": "gt", "args": [_column("total"), {"op": "literal", "value": 1}]}]}
    short, intent = _single_step("filter", {"condition": condition})
    with pytest.raises(ValueError, match="is_null 需要 1 個 args"):
        validate_workflow(short, ["team", "hits", "total"], intent)
    full = expand_null_checks(short)
    validate_workflow(full, ["team", "hits", "total"], intent)
    assert full.steps[0].parameters["condition"]["args"][0]["args"] == [{"op": "is_null", "args": [_column("hits")]}]
    assert full.steps[0].parameters["condition"]["args"][1] == condition["args"][1]
    frame = pd.DataFrame({"team": ["A", "B", "C"], "hits": [1.0, None, 2.0], "total": [2, 2, 1]})
    assert apply_tool("filter", [frame], full.steps[0].parameters, version=2)[0]["team"].tolist() == ["A"]


@pytest.mark.parametrize("check", [
    {"op": "is_null"},
    {"op": "is_null", "column": "hits", "value": 0},
    {"op": "is_null", "args": [_column("hits"), _column("total")]},
])
def test_unclear_null_checks_are_left_for_validation_to_reject(check):
    workflow, intent = _single_step("filter", {"condition": check})
    expanded = expand_null_checks(workflow)
    assert expanded == workflow
    with pytest.raises(ValueError, match="is_null 需要 1 個 args"):
        validate_workflow(expanded, ["team", "hits", "total"], intent)


@pytest.mark.parametrize("reverse", [False, True])
def test_derive_may_fill_the_nulls_of_a_column_in_place(reverse):
    formulas = {"hits": _fill("hits"), "rate": {"op": "divide", "args": [_fill("hits"), _column("total")]}}
    if reverse:
        formulas = dict(reversed(formulas.items()))
    workflow, intent = _single_step("derive", {"columns": formulas})
    frame = pd.DataFrame({"team": ["A", "B"], "hits": [1.0, None], "total": [2, 4]})
    validate_workflow(workflow, list(frame.columns), intent)
    validate_semantics(workflow, {"source": frame})
    result, _ = apply_tool("derive", [frame], workflow.steps[0].parameters, version=2)
    assert result["hits"].tolist() == [1, 0] and result["rate"].tolist() == [0.5, 0]
    assert frame["hits"].isna().tolist() == [False, True]


def test_an_unused_step_is_named_with_the_way_out():
    workflow, intent = _single_step("filter", {"condition": {"op": "eq", "args": [
        _column("team"), {"op": "literal", "value": "A"}]}})
    left_out = workflow.steps[0].model_copy(update={"id": "left_out_count"})
    workflow = workflow.model_copy(update={"steps": [*workflow.steps, left_out]})
    with pytest.raises(ValueError, match="多餘步驟：left_out_count.*新增一個 chart_type=table 的 output"):
        validate_workflow(workflow, ["team", "hits", "total"], intent)


def test_overwriting_a_column_is_named_with_the_way_out():
    workflow, intent = _single_step("cast", {"casts": [{"column": "total", "dtype": "text", "output": "hits"}]})
    with pytest.raises(ValueError, match="覆寫既有欄位：hits.*rename"):
        validate_workflow(workflow, ["team", "hits", "total"], intent)


@pytest.mark.parametrize("formulas", [
    {"hits": {"op": "add", "args": [_column("hits"), {"op": "literal", "value": 1}]}},
    {"hits": _fill("total")},
    {"hits": _fill("hits", None)},
    {"hits": {"op": "coalesce", "args": [_column("hits"), _column("total")]}},
    {"hits": _fill("hits"), "rate": {"op": "divide", "args": [_column("hits"), _column("total")]}},
    {"hits": _fill("hits"), "other": _fill("hits", 1)},
])
def test_derive_still_rejects_any_other_overwrite(formulas):
    workflow, intent = _single_step("derive", {"columns": formulas})
    with pytest.raises(ValueError, match="覆寫既有欄位"):
        validate_workflow(workflow, ["team", "hits", "total"], intent)
