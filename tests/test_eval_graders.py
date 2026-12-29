"""Check the graders themselves, offline: wrong answers must fail and recorded runs must still agree.

Each mutation breaks one thing in a real, passing run stored under eval-results/.
"""
import copy
import json
from pathlib import Path

import pytest

from scripts.run_evals import load_suite, regrade, score_answer, score_case, score_numeric

FIXTURES = Path("evals/fixtures")
PASSING = Path("eval-results/heldout-v1-after-join-check")
CASES, _, TOLERANCE = load_suite(FIXTURES / "heldout-v1")
BY_ID = {case["id"]: case for case in CASES}


def passing_run(case_id):
    artifact = json.loads((PASSING / f"artifacts/{case_id}-r1.json").read_text(encoding="utf-8"))
    return copy.deepcopy(artifact["run"]), artifact["trace"]


def edit_column(run, column, change):
    edited = 0
    for chart in run["result"]["charts"]:
        for row in chart["table"]:
            if column in row:
                row[column] = change(row[column])
                edited += 1
    assert edited, f"no {column} column to change"


def reverse_rows(run):
    for chart in run["result"]["charts"]:
        chart["table"].reverse()


def drop_first_row(run):
    for chart in run["result"]["charts"]:
        chart["table"].pop(0)


def hide_unmatched(run):
    # The tool-written limitations stay: they do not show that the agent told the user.
    assert any("左表未匹配 2 列" in note for note in run["result"]["limitations"])
    run["result"]["answer"] = "南區金額最高，中區最低。"


MUTATIONS = {
    "wrong month": ("mom_growth_with_gap",
                    lambda run: edit_column(run, "month", lambda _: "1999-01")),
    "shifted month": ("mom_growth_with_gap", lambda run: edit_column(
        run, "month", lambda value: f"{value[:5]}{int(value[5:7]) + 1:02}")),
    "gap compared anyway": ("mom_growth_with_gap", lambda run: edit_column(
        run, "mom_growth_percent", lambda value: 21.2 if value is None else value)),
    "unmatched count not stated": ("region_shipment_totals", hide_unmatched),
    "wrong unmatched count": ("region_shipment_totals", lambda run: run["result"].update(
        answer=run["result"]["answer"].replace("2 筆", "12 筆"))),
    "top 3 reversed": ("top_stores_by_amount", reverse_rows),
    "row missing": ("top_stores_by_amount", drop_first_row),
    "wrong amount": ("top_stores_by_amount",
                     lambda run: edit_column(run, "total_amount", lambda value: value + 1)),
    "wrong share": ("store_share_within_region",
                    lambda run: edit_column(run, "region_share_percent", lambda value: value / 2)),
    "zero code counted": ("survey_score_with_code",
                          lambda run: edit_column(run, "valid_responses", lambda value: value + 1)),
    "unknowns in denominator": ("churn_rate_by_plan",
                                lambda run: edit_column(run, "known_customers", lambda value: value + 1)),
}


@pytest.mark.parametrize(("case_id", "mutate"), MUTATIONS.values(), ids=MUTATIONS.keys())
def test_a_broken_answer_fails(case_id, mutate):
    run, trace = passing_run(case_id)
    assert score_case(BY_ID[case_id], run, trace, TOLERANCE)["passed"]
    mutate(run)
    assert not score_case(BY_ID[case_id], run, trace, TOLERANCE)["passed"]


@pytest.mark.parametrize("spelling", ["{}-{}", "{}/{}", "{}-{}-01", "{}-{}-01T00:00:00", "{}年{}月"])
def test_month_is_graded_by_calendar_month_not_format(spelling):
    run, _ = passing_run("mom_growth_with_gap")
    edit_column(run, "month", lambda value: spelling.format(value[:4], value[5:7]))
    assert score_numeric(BY_ID["mom_growth_with_gap"], run, TOLERANCE) == (1.0, [])


@pytest.mark.parametrize(("case_id", "column"), [
    ("real_bike_monthly_growth", "month"), ("real_taiwan_exchange_growth", "月別")])
def test_v3_months_are_graded_by_calendar_month(case_id, column):
    cases, _, tolerance = load_suite(FIXTURES / "synthetic-v3")
    case = next(item for item in cases if item["id"] == case_id)

    def graded(spell):
        rows = [{**row, column: spell(row[column][:7])} for row in case["expected_table"]]
        return score_numeric(case, {"result": {"charts": [{"table": rows}]}}, tolerance)

    assert graded(str) == graded(lambda month: f"{month}-01T00:00:00") == (1.0, [])
    assert graded(lambda month: f"1999{month[4:]}")[0] < 1


@pytest.mark.parametrize("case_id", [
    "quarterly_ytd_to_qoq", "real_bike_monthly_growth", "real_taiwan_exchange_growth"])
def test_v3_time_series_are_graded_by_row_order_not_by_a_sort_step(case_id):
    cases, _, tolerance = load_suite(FIXTURES / "synthetic-v3")
    case = next(item for item in cases if item["id"] == case_id)
    assert "sort" not in case["evaluation"]["required_tools"]
    rows = case["expected_table"]
    assert score_numeric(case, {"result": {"charts": [{"table": rows}]}}, tolerance) == (1.0, [])
    assert score_numeric(case, {"result": {"charts": [{"table": rows[::-1]}]}}, tolerance)[0] < 1


@pytest.mark.parametrize("answer", [
    "對不到門市的出貨共 2 筆，未計入任何區域。",
    "有兩筆出貨無法對應門市。",
    "- 合計如上\n- 未匹配：2 列",
])
def test_unmatched_count_accepts_different_wording(answer):
    assert score_answer(BY_ID["region_shipment_totals"], {"result": {"answer": answer}}) == (1.0, [])


def test_unmatched_count_must_be_in_the_same_sentence():
    run = {"result": {"answer": "北區有 2 筆出貨。部分出貨對不到門市。"}}
    assert score_answer(BY_ID["region_shipment_totals"], run)[0] == 0


# An agent that always gives the same non-answer may pass only the cases where that is right.
DO_NOTHING = {
    "failed": ({"status": "failed"}, set()),
    "completed without output": ({"status": "completed", "result": {"charts": []}}, set()),
    "always clarify": ({"status": "needs_clarification"}, {"clarify", "reject"}),
    "always unsupported": ({"status": "failed", "planning_report": {
        "attempts": [{"issues": [{"kind": "missing_tool"}]}]}}, {"unsupported"}),
}


@pytest.mark.parametrize("suite", ["synthetic-v1", "synthetic-v2", "synthetic-v3",
                                   "heldout-v1", "heldout-v2", "boundary-v1", "ranking-v1", "dates-v1",
                                   "terms-v1", "answers-v1", "asides-v1", "heldout-v3", "units-v1", "followups-v1"])
@pytest.mark.parametrize(("run", "allowed"), DO_NOTHING.values(), ids=DO_NOTHING.keys())
def test_do_nothing_agent_earns_nothing(suite, run, allowed):
    cases, _, tolerance = load_suite(FIXTURES / suite)
    passed = {case["expected_outcome"] for case in cases
              if score_case(case, copy.deepcopy(run), [], tolerance)["passed"]}
    assert passed <= allowed


@pytest.mark.parametrize("directory", ["heldout-v1", "heldout-v1-after-join-check", "synthetic-v2_20261028_2"])
def test_recorded_runs_keep_their_score(directory):
    changed = [item for item in regrade(Path("eval-results") / directory)
               if item["passed"] != item["recorded"]]
    assert changed == []
