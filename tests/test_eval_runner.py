import json
from pathlib import Path

import pytest

from scripts.run_evals import (
    classify_outcome,
    load_suite,
    score_case,
    score_contracts,
    score_numeric,
)


def event_rate_run():
    contract = {"operation": "event_rate", "group_by": ["group"],
                "events": ["converted", "returned"], "denominator": "valid_event_rows",
                "missing_policy": "exclude"}
    rows = []
    expected = {
        "A": (8, 4, 50.0), "B": (8, 2, 25.0),
        "C": (10, 0, 0.0), "D": (0, None, None),
    }
    for group, (valid, positive, rate) in expected.items():
        rows.append({"group": group, "event": "converted", "event_count": positive,
                     "valid_rows": valid, "rate_percent": rate})
        rows.append({"group": group, "event": "returned", "event_count": 4,
                     "valid_rows": 10, "rate_percent": 40.0})
    workflow = {"steps": [{"id": "rates", "tool": "arithmetic", "inputs": ["joined"],
                            "parameters": {"left": "event_count", "right": "valid_rows",
                                           "operation": "divide", "scale": 100,
                                           "output": "rate_percent"}, "purpose": "事件率"}],
                "outputs": [{"source": "rates", "requirement_ids": ["r"],
                             "title": "事件率", "chart_type": "bar", "x": "group",
                             "y": "rate_percent", "series": "event"}]}
    plan = {"intent": {"contracts": [contract], "joins": []}, "workflow": workflow}
    return {"status": "completed", "sources": [], "plan": plan,
            "planning_report": {"intent": plan["intent"]},
            "result": {"plan": plan, "charts": [{"table": rows}]}}


def test_suite_and_specs_have_matching_cases():
    cases, metadata, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    assert len(cases) == 10
    assert set(metadata) == {"events.csv", "customers.csv", "orders.csv",
                             "customers_duplicate.csv", "monthly.csv"}
    assert tolerance == {"absolute": 1e-6, "relative": 1e-6}
    assert all("contracts" in case["evaluation"] for case in cases)


def test_event_rate_case_scores_contract_values_and_trace():
    cases, _, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "event_rates")
    trace = [{"id": 1, "stage": "confirmation", "status": "approved", "payload": {}},
             {"id": 2, "stage": "tool:arithmetic", "status": "completed", "payload": {}}]
    score = score_case(case, event_rate_run(), trace, tolerance)
    assert score["passed"]
    assert score["scores"] == {"outcome": 1.0, "contract": 1.0,
                               "numeric": 1.0, "answer": 1.0, "ranking": 1.0, "trace": 1.0}


def test_early_tool_execution_and_wrong_outcome_fail():
    cases, _, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "event_rates")
    trace = [{"id": 1, "stage": "tool:aggregate", "status": "completed", "payload": {}},
             {"id": 2, "stage": "confirmation", "status": "approved", "payload": {}}]
    score = score_case(case, event_rate_run(), trace, tolerance)
    assert not score["passed"] and score["scores"]["trace"] == 0
    failed = {"status": "failed", "planning_report": {"intent": {"contracts": [], "joins": []}}}
    assert classify_outcome(failed) == "error"
    failed["planning_report"]["intent"]["contracts"] = [{"operation": "unsupported"}]
    assert classify_outcome(failed) == "unsupported"


def test_only_failed_assert_is_classified_as_a_deliberate_rejection():
    failed = {"status": "failed", "execution_report": [
        {"step_id": "keys", "tool": "assert", "status": "failed", "error": "鍵重複"},
    ]}
    assert classify_outcome(failed) == "reject"
    failed["execution_report"][0]["tool"] = "aggregate"
    assert classify_outcome(failed) == "error"
    failed["planning_report"] = {"attempts": [{"issues": [{"code": "join_cardinality"}]}]}
    assert classify_outcome(failed) == "reject"


def records_case():
    return {
        "expected_table": [{"group": "A", "value": 10}, {"group": "B", "value": 20}],
        "evaluation": {"numeric_scorer": "records", "row_keys": ["group"],
                       "output_columns": ["group", "value"]},
    }


def records_run(*tables):
    outputs = [{"source": f"out_{index}", "title": f"輸出 {index}"}
               for index in range(len(tables))]
    charts = [{"title": f"輸出 {index}", "table": table}
              for index, table in enumerate(tables)]
    return {"plan": {"workflow": {"outputs": outputs}}, "result": {"charts": charts}}


def test_records_scorer_rejects_extra_and_duplicate_key_rows():
    case = records_case()
    tolerance = {"absolute": 1e-6, "relative": 1e-6}
    extra = records_run([
        {"group": "A", "value": 10}, {"group": "B", "value": 20},
        {"group": "C", "value": 999},
    ])
    score, failures = score_numeric(case, extra, tolerance)
    assert score < 1
    assert any("多出 1 列" in failure for failure in failures)

    duplicate = records_run([
        {"group": "A", "value": 10}, {"group": "A", "value": 999},
        {"group": "B", "value": 20},
    ])
    score, failures = score_numeric(case, duplicate, tolerance)
    assert score < 1
    assert any("row_keys 重複" in failure for failure in failures)


def test_records_scorer_does_not_pool_partial_rows_across_charts():
    case = records_case()
    run = records_run([{"group": "A", "value": 10}], [{"group": "B", "value": 20}])
    score, failures = score_numeric(case, run, {"absolute": 1e-6, "relative": 1e-6})
    assert score == 0
    assert any("多個輸出表" in failure for failure in failures)


@pytest.mark.parametrize("main_first", [True, False])
def test_records_scorer_grades_the_table_that_contains_the_extra_one(main_first):
    tolerance = {"absolute": 1e-6, "relative": 1e-6}

    def graded(main, extra):
        tables = (main, extra) if main_first else (extra, main)
        return score_numeric(records_case(), records_run(*tables), tolerance)

    right = [{"group": "A", "value": 10}, {"group": "B", "value": 20}]
    assert graded(right, [{"group": "B", "value": 20}]) == (1.0, [])
    # The extra table must not hide a wrong main table, nor contradict a right one.
    assert graded([{"group": "A", "value": 11}, {"group": "B", "value": 20}],
                  [{"group": "B", "value": 20}])[0] < 1
    assert graded([*right, {"group": "C", "value": 30}], right)[0] < 1
    assert graded(right, [{"group": "B", "value": 21}])[0] == 0
    assert graded(right, [{"group": "B", "value": 20}, {"group": "B", "value": 20}])[0] == 0


def test_records_scorer_accepts_repeated_identical_views_of_one_output():
    case = records_case()
    rows = [{"group": "A", "value": 10}, {"group": "B", "value": 20}]
    score, failures = score_numeric(
        case, records_run(rows, list(reversed(rows))), {"absolute": 1e-6, "relative": 1e-6},
    )
    assert score == 1
    assert failures == []


def test_output_title_can_select_the_intended_complete_table():
    case = records_case()
    case["evaluation"]["output_title"] = "輸出 1"
    run = records_run(
        [{"group": "A", "value": 999}, {"group": "B", "value": 999}],
        [{"group": "A", "value": 10}, {"group": "B", "value": 20}],
    )
    score, failures = score_numeric(
        case, run, {"absolute": 1e-6, "relative": 1e-6},
    )
    assert score == 1
    assert failures == []


def test_legacy_numeric_scorers_reject_unexpected_rows_by_default():
    cases, _, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "event_rates")
    run = event_rate_run()
    run["result"]["charts"][0]["table"].append({
        "group": "EXTRA", "event": "converted", "event_count": 1,
        "valid_rows": 1, "rate_percent": 100,
    })
    score, failures = score_numeric(case, run, tolerance)
    assert score < 1
    assert failures == ["實際輸出多出 1 列"]


def test_safe_clarification_is_accepted_for_duplicate_join_keys():
    cases, _, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "duplicate_join")
    run = {"status": "needs_clarification", "sources": [],
           "planning_report": {"intent": {"contracts": [], "joins": []}}}
    score = score_case(case, run, [], tolerance)
    assert score["passed"]
    assert score["actual_outcome"] == "clarify"
    assert score["scores"]["contract"] == 1.0


def test_date_column_is_not_double_counted_as_a_grouping_dimension():
    cases, _, _ = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "observed_growth")
    contract = json.loads(json.dumps(case["evaluation"]["contracts"][0]))
    contract["group_by"] = [contract["date_column"], *contract["group_by"]]
    run = {"sources": [], "planning_report": {
        "intent": {"contracts": [contract], "joins": []}}}
    score, failures = score_contracts(case, run)
    assert score == 1.0
    assert failures == []


def test_join_numeric_score_requires_unmatched_row_diagnostic():
    cases, _, tolerance = load_suite(Path("evals/fixtures/synthetic-v1"))
    case = next(item for item in cases if item["id"] == "join_totals")
    output = {"source": "totals", "x": "region", "y": "amount"}
    run = {"plan": {"workflow": {"steps": [], "outputs": [output]}},
           "result": {"charts": [{"table": case["expected_table"]}],
                      "limitations": ["合併左表未匹配 2 列；右表未匹配 1 列；空關聯鍵不互相匹配"]}}
    score, failures = score_numeric(case, run, tolerance)
    assert score == 1.0 and failures == []
    run["result"]["limitations"] = []
    score, failures = score_numeric(case, run, tolerance)
    assert score < 1.0
    assert failures == ["缺少 join 診斷：左表未匹配 2 列"]


def test_generated_evaluation_specs_match_checked_in_fixture(tmp_path):
    from scripts.generate_eval_data import write_bundle

    generated = tmp_path / "generated"
    write_bundle(generated)
    expected = json.loads((generated / "evaluation_specs.json").read_text())
    actual = json.loads(Path("evals/fixtures/synthetic-v1/evaluation_specs.json").read_text())
    assert actual == expected
    expected_goldens = json.loads((generated / "golden_cases.json").read_text())
    actual_goldens = json.loads(Path("evals/fixtures/synthetic-v1/golden_cases.json").read_text())
    assert actual_goldens == expected_goldens


def test_v2_capability_diagnosis_missing_tool_is_classified_as_unsupported():
    # The v2 pipeline records the verdict in `kind`; the code names the diagnosis step.
    failed = {"status": "failed", "planning_report": {"attempts": [{"issues": [
        {"kind": "missing_tool", "code": "capability_diagnosis", "stage": "workflow"}]}]}}
    assert classify_outcome(failed) == "unsupported"
    failed["planning_report"]["attempts"][0]["issues"][0]["kind"] = "invalid_plan"
    assert classify_outcome(failed) == "error"
