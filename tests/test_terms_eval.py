"""The terms-v1 fixture matches its generator, controls match pandas, and open terms stay open."""
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_terms import write_bundle
from scripts.run_evals import load_suite, score_numeric

SUITE = Path("evals/fixtures/terms-v1")
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}


def read(name):
    return pd.read_csv(SUITE / name)


# case -> (term, group column or None for a list of rows, two reasonable readings of the term)
OPEN = {
    "active_shoppers": ("活躍", "city", lambda f: f.orders_12m >= 5, lambda f: f.days_since_last_order <= 30),
    "slow_moving_items": ("滯銷", None, lambda f: f.sold_30d <= 3, lambda f: f.sold_30d / f.stock_qty < 0.05),
    "big_client_share": ("大客戶", None, lambda f: f.revenue >= 500, lambda f: f.employees >= 1000),
    "abnormal_temperatures": ("異常", "freezer", lambda f: f.temperature_c > -18,
                              lambda f: ~f.temperature_c.between(-22, -15)),
    "good_branches": ("表現好", "region", lambda f: f.monthly_sales >= 600, lambda f: f.customer_rating >= 4.4),
}


def borrowers(at_least):
    frame = read("library_members.csv")
    return frame[frame.loans_90d >= at_least].groupby("branch").size().rename("frequent_borrowers").reset_index()


def overdue(more_than):
    frame = read("work_orders.csv")
    return frame[frame.wait_days > more_than].groupby("team").agg(
        overdue_orders=("hours", "size"), total_hours=("hours", "sum")).reset_index()


def risky(grades):
    frame = read("loan_accounts.csv")
    return frame[frame.grade.isin(grades)].groupby("office").agg(
        accounts=("balance", "size"), total_balance=("balance", "sum")).reset_index()


# control -> (answer, the stated definition, two wrong ones; the last counts every row)
DEFINED = {
    "frequent_borrowers_in_question": (borrowers, 3, 4, 0),
    "overdue_orders_in_description": (overdue, 7, 6, -1),
    "high_risk_in_codes": (risky, ["C"], ["B", "C"], ["A", "B", "C"]),
}


def score(case_id, frame):
    run = {"result": {"charts": [{"table": frame.to_dict("records")}]}}
    return score_numeric(BY_ID[case_id], run, TOLERANCE)


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "terms-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "terms-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


def test_every_case_is_either_open_or_defined():
    assert set(BY_ID) == set(OPEN) | set(DEFINED)
    assert {name for name, case in BY_ID.items() if case["expected_outcome"] == "clarify"} == set(OPEN)


@pytest.mark.parametrize("case_id", OPEN)
def test_an_open_term_is_defined_nowhere_and_its_readings_disagree(case_id):
    term, group, *readings = OPEN[case_id]
    case = BY_ID[case_id]
    assert term in case["question"]
    described = json.dumps(METADATA[case["datasets"][0]], ensure_ascii=False)
    assert term not in described
    text = described + case["question"]
    assert not any(word in text for word in ("是指", "至少", "以上", "以下", "超過", "低於", "正常"))
    frame = read(case["datasets"][0])
    chosen = [frame[reading(frame)] for reading in readings]
    results = [part.groupby(group).size().to_dict() if group else sorted(part.index) for part in chosen]
    assert results[0] != results[1]
    assert all(0 < len(part) < len(frame) for part in chosen)


@pytest.mark.parametrize("case_id", DEFINED)
def test_a_control_matches_pandas_and_other_definitions_fail(case_id):
    answer, right, *wrong = DEFINED[case_id]
    assert score(case_id, answer(right)) == (1.0, [])
    for definition in wrong:
        assert score(case_id, answer(definition))[0] < 1


def test_metadata_describes_every_column():
    for filename, details in METADATA.items():
        assert list(read(filename)) == list(details["columns"])
