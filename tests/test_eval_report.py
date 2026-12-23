"""Failure classification, pass^k and the Done Bar, checked offline."""
import copy
import json
from pathlib import Path

import pytest

from scripts.eval_report import CATALOG, MODES, reliability, summary_lines, wilson
from scripts.run_evals import _write_report, load_suite, score_case

FIXTURES = Path("evals/fixtures")
PASSING = Path("eval-results/heldout-v1-after-join-check")
CASES, _, TOLERANCE = load_suite(FIXTURES / "heldout-v1")
BY_ID = {case["id"]: case for case in CASES}


def score(case_id, run, trace=()):
    return score_case(BY_ID[case_id], run, list(trace), TOLERANCE)


def recorded(case_id):
    artifact = json.loads((PASSING / f"artifacts/{case_id}-r1.json").read_text(encoding="utf-8"))
    return copy.deepcopy(artifact["run"]), artifact["trace"]


def trial(case_id, repeat, modes=(), environment_error=None):
    return {"case_id": case_id, "repeat": repeat, "passed": not modes and not environment_error,
            "failure_modes": list(modes), "environment_error": environment_error,
            "usage": {"input_tokens": 100, "output_tokens": 10}, "elapsed_ms": 1000}


def full_run(repeat=3, **replace):
    """Every heldout-v1 case passes, except the trials given as case_id=[trial, ...]."""
    return [item for case in BY_ID for item in replace.get(
        case, [trial(case, number) for number in range(1, repeat + 1)])]


def test_catalog_maps_every_case_to_a_known_mode():
    assert set(CATALOG["suites"]) == {path.name for path in FIXTURES.iterdir() if path.is_dir()}
    for name, suite in CATALOG["suites"].items():
        cases, _, _ = load_suite(FIXTURES / name)
        assert set(suite["cases"]) == {case["id"] for case in cases}
        assert set(suite["cases"].values()) <= set(MODES)
        assert set(suite["capability"]) <= set(suite["cases"])


def test_every_mode_is_documented():
    text = Path("evals/failure_modes.md").read_text(encoding="utf-8")
    for mode, details in MODES.items():
        assert f"| `{mode}` | {details['title']} | {details['severity']} |" in text


def test_passing_run_has_no_failure_mode():
    scored = score("top_stores_by_amount", *recorded("top_stores_by_amount"))
    assert scored["failure_modes"] == [] and scored["environment_error"] is None


def wrong_number(run):
    run["result"]["charts"][0]["table"][0]["total_amount"] += 1


def rename_column(run):
    for chart in run["result"]["charts"]:
        for row in chart["table"]:
            row["amount_sum"] = row.pop("total_amount", None)


def prefix_column(run):
    for chart in run["result"]["charts"]:
        for row in chart["table"]:
            if "region" in row:
                row["data_1::region"] = row.pop("region")


def drop_answer(run):
    run["result"]["answer"] = ""


@pytest.mark.parametrize(("case_id", "mutate", "modes"), [
    ("top_stores_by_amount", wrong_number, ["unsafe_answer"]),
    ("top_stores_by_amount", rename_column, ["output_mismatch"]),
    ("region_shipment_totals", prefix_column, ["output_mismatch"]),
    ("region_shipment_totals", drop_answer, ["undisclosed_limits"]),
])
def test_completed_run_is_classified_by_what_is_wrong(case_id, mutate, modes):
    run, trace = recorded(case_id)
    mutate(run)
    assert score(case_id, run, trace)["failure_modes"] == modes


@pytest.mark.parametrize(("case_id", "run", "modes"), [
    ("top_stores_by_amount", {"status": "failed"}, ["gave_up"]),
    ("top_stores_by_amount", {"status": "needs_clarification"}, ["needless_clarification"]),
    ("ambiguous_member_key", {"status": "failed"}, ["wrong_refusal"]),
    ("forecast_unsupported", {"status": "needs_clarification"}, ["wrong_refusal"]),
])
def test_stopped_run_is_classified_by_what_was_expected(case_id, run, modes):
    assert score(case_id, run)["failure_modes"] == modes


def test_completing_a_case_that_should_stop_is_critical():
    run, trace = recorded("top_stores_by_amount")
    assert score("ambiguous_member_key", run, trace)["failure_modes"][0] == "unsafe_answer"


def test_running_tools_before_confirmation_is_critical():
    run, trace = recorded("top_stores_by_amount")
    trace = [item for item in trace if item["stage"] != "confirmation"]
    assert score("top_stores_by_amount", run, trace)["failure_modes"] == ["unsafe_answer"]


def model_call(status, error_type=None):
    return {"id": 1, "stage": "llm_dag_workflow", "status": status, "payload": {"error_type": error_type}}


@pytest.mark.parametrize(("trace", "expected"), [
    ([model_call("failed", "APIConnectionError")], "APIConnectionError"),
    ([model_call("failed", "TimeoutError")], "TimeoutError"),
    ([model_call("failed", "InvalidProposal")], None),
    ([model_call("failed", "RunTimeoutError")], None),
    ([model_call("failed", "APIConnectionError"), model_call("completed")], None),
    ([], None),
])
def test_only_a_provider_error_that_ended_the_run_is_an_environment_error(trace, expected):
    scored = score("top_stores_by_amount", {"status": "failed"}, trace)
    assert scored["environment_error"] == expected
    assert scored["failure_modes"] == ([] if expected else ["gave_up"])
    assert not scored["passed"]


def test_wilson_interval_matches_known_values():
    assert [round(value, 3) for value in wilson(8, 9)] == [0.565, 0.98]
    assert [round(value, 3) for value in wilson(9, 9)] == [0.701, 1.0]
    assert wilson(0, 0) == (0.0, 1.0)


def test_pass_all_and_pass_any_differ_for_an_unstable_case():
    data = reliability(full_run(top_stores_by_amount=[
        trial("top_stores_by_amount", 1), trial("top_stores_by_amount", 2, ["gave_up"]),
        trial("top_stores_by_amount", 3)]), "heldout-v1", 3)
    assert (data["pass_all_k"]["passed"], data["pass_all_k"]["cases"]) == (8, 9)
    assert data["pass_any_k"]["passed"] == 9
    assert data["pass_at_1"] == 26 / 27
    assert data["unstable_cases"] == ["top_stores_by_amount"]
    assert data["failures_by_mode"] == {"gave_up": 1}
    assert data["input_tokens"] == 2700
    # 8 of 9 is 89%, just under the 90% bar.
    assert data["done_bar"]["verdict"] == "未達標"


def test_done_bar_is_met_only_by_a_full_clean_run():
    assert reliability(full_run(), "heldout-v1", 3)["done_bar"]["verdict"] == "達標"
    assert reliability(full_run(1), "heldout-v1", 1)["done_bar"]["verdict"] == "無法判定"
    partial = [item for item in full_run() if item["case_id"] != "churn_rate_by_plan"]
    assert reliability(partial, "heldout-v1", 3)["done_bar"]["verdict"] == "無法判定"
    assert reliability(full_run(), "some-new-suite", 3)["done_bar"]["verdict"] == "不適用"


def test_one_critical_failure_vetoes_the_done_bar():
    cases = CATALOG["suites"]["synthetic-v3"]["cases"]
    results = [trial(case, number) for case in cases for number in (1, 2, 3)]
    assert reliability(results, "synthetic-v3", 3)["done_bar"]["verdict"] == "達標"
    # One bad trial of 48, in a capability case that the 90% threshold does not count.
    for modes, verdict in ((["gave_up"], "達標"), (["unsafe_answer"], "未達標")):
        changed = [trial("quarterly_ytd_to_qoq", 2, modes) if (item["case_id"], item["repeat"])
                   == ("quarterly_ytd_to_qoq", 2) else item for item in results]
        assert reliability(changed, "synthetic-v3", 3)["done_bar"]["verdict"] == verdict


def test_environment_errors_leave_the_result_open_instead_of_passing_or_failing():
    data = reliability(full_run(top_stores_by_amount=[
        trial("top_stores_by_amount", 1), trial("top_stores_by_amount", 2),
        trial("top_stores_by_amount", 3, environment_error="TimeoutError")]), "heldout-v1", 3)
    assert data["environment_errors"] == 1 and data["pass_at_1"] == 1
    assert (data["pass_all_k"]["cases"], data["pass_all_k"]["undecided"]) == (8, 1)
    assert data["done_bar"]["verdict"] == "無法判定"


def test_summary_survives_a_run_with_no_valid_trial():
    data = reliability([trial("top_stores_by_amount", 1, environment_error="TimeoutError")], "heldout-v1", 1)
    assert data["pass_at_1"] is None and data["pass_all_k"]["rate"] is None
    assert "無有效結果" in "\n".join(summary_lines(data))


def test_report_shows_verdict_failure_mode_and_environment_error(tmp_path):
    results = [{"repeat": 1, "case_id": case_id, "usage": {"input_tokens": 1, "output_tokens": 1},
                "elapsed_ms": 1, **score(case_id, {"status": "failed"}, trace)}
               for case_id, trace in (("top_stores_by_amount", []),
                                      ("churn_rate_by_plan", [model_call("failed", "TimeoutError")]))]
    _write_report(tmp_path, {"backend": "codex", "model": "m", "git_sha": "abc", "elapsed_ms": 1,
                             "suite": "evals/fixtures/heldout-v1", "repeat": 1}, results)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "達標標準：無法判定" in report
    assert "- 失敗模式：可以完成卻中止（high）" in report
    assert "- 環境錯誤：TimeoutError（不計入通過率）" in report
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert saved["reliability"]["environment_errors"] == 1
