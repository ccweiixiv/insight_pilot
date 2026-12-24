"""The ranking-v1 fixture matches its generator, pandas agrees, and a reversed order fails."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_ranking import write_bundle
from scripts.run_evals import load_suite, score_numeric

SUITE = Path("evals/fixtures/ranking-v1")
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}


def read(name):
    return pd.read_csv(SUITE / name)


def top_two(frame, group, value, ascending):
    frame = frame.sort_values([group, value], ascending=[True, ascending])
    frame["position"] = frame.groupby(group).cumcount() + 1
    return frame[frame.position <= 2]


def best_sellers(ascending=False):
    totals = read("store_sales.csv").groupby(["store", "product"]).amount.sum().rename(
        "total_amount").reset_index()
    return top_two(totals, "store", "total_amount", ascending)


def fastest(ascending=True):
    return top_two(read("race_times.csv"), "age_group", "minutes", ascending)


def agents(ascending=False):
    frame = read("signed_contracts.csv").sort_values("signed_amount", ascending=ascending)
    return frame.assign(position=range(1, len(frame) + 1))


def cumulative(ascending=False):
    frame = read("item_revenue.csv").sort_values("revenue", ascending=ascending)
    return frame.assign(cumulative_percent=frame.revenue.cumsum() / frame.revenue.sum() * 100)


def running(ascending=True):
    frame = read("fund_deposits.csv").sort_values(["chapter", "month"], ascending=[True, ascending])
    return frame.assign(running_total=frame.groupby("chapter").deposit.cumsum())


def latest(ascending=True):
    return read("customer_orders.csv").sort_values("ordered_on", ascending=ascending).groupby(
        "customer").tail(1)


ANSWERS = {
    "best_sellers_per_store": best_sellers, "fastest_runners_per_group": fastest, "agent_ranking": agents,
    "cumulative_revenue_share": cumulative, "running_deposits": running,
    "latest_order_per_customer": latest,
}


def score(case_id, frame):
    run = {"result": {"charts": [{"table": frame.to_dict("records")}]}}
    return score_numeric(BY_ID[case_id], run, TOLERANCE)


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "ranking-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "ranking-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


@pytest.mark.parametrize("case_id", BY_ID)
def test_golden_matches_pandas_and_the_opposite_direction_fails(case_id):
    answer = ANSWERS[case_id]
    assert score(case_id, answer()) == (1.0, [])
    default = answer.__defaults__[0]
    assert score(case_id, answer(not default))[0] < 1


def test_metadata_describes_every_column():
    for filename, details in METADATA.items():
        assert list(read(filename)) == list(details["columns"])
