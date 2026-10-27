import math

import pandas as pd
import pytest

from backend.models import AgentReview, DagIntent, ToolWorkflow
from backend.workflow import apply_tool, execute_workflow, validate_workflow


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
