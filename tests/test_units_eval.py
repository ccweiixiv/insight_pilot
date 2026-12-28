"""The units-v1 fixture matches its generator, its goldens match pandas, and wrong factors fail."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_units import write_bundle
from scripts.run_evals import load_suite, score_numeric

SUITE = Path("evals/fixtures/units-v1")
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}


def read(name):
    return pd.read_csv(SUITE / name)


def total(name, by, column, output, factor, how="sum"):
    return (read(name).groupby(by)[column].agg(how) / factor).rename(output).reset_index()


def company(factor):
    frame = read("listed_revenue.csv").query("company == '海陽電子'")
    return frame.assign(revenue_yi=frame.revenue / factor)[["company", "revenue_yi"]]


def domestic(factor):
    frame = read("listed_revenue.csv").merge(read("overseas_revenue.csv"))
    return frame.assign(domestic_yi=frame.revenue / factor - frame.overseas / 10_000)[["company", "domestic_yi"]]


def per_people(base):
    frame = read("city_cases.csv")
    return frame.assign(cases_per_100k=frame.cases / frame.population * base)[["city", "cases_per_100k"]]


def share(base):
    result = total("region_sales.csv", "region", "sales", "share_percent", 1)
    return result.assign(share_percent=result.share_percent / result.share_percent.sum() * base)


def largest(factor):
    frame = read("listed_revenue.csv").nlargest(3, "revenue")
    return frame.assign(revenue=frame.revenue / factor)[["company", "revenue"]]


ANSWERS = {
    "company_revenue_yi": (company, 100_000),
    "region_sales_yi": (lambda f: total("region_sales.csv", "region", "sales", "sales_yi", f), 100_000),
    "average_order_wan": (
        lambda f: total("furniture_orders.csv", "channel", "amount", "avg_order_wan", f, "mean"), 10_000),
    "budget_yi": (lambda f: total("ministry_budget.csv", "department", "budget", "budget_yi", f), 10_000),
    "port_weight_tonnes": (lambda f: total("shipments.csv", "port", "weight", "tonnes", f), 1_000),
    "machine_hours": (lambda f: total("machine_runs.csv", "machine", "duration", "hours", f), 60),
    "domestic_revenue_yi": (domestic, 100_000),
    "revenue_as_stored": (largest, 1),
    "cases_per_100k": (per_people, 100_000),
    "sales_share": (share, 100),
}


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "units-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "units-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


@pytest.mark.parametrize("case_id", BY_ID)
def test_the_answer_matches_pandas_and_a_wrong_factor_fails(case_id):
    answer, right = ANSWERS[case_id]
    for factor, passes in ((right, True), (right * 10, False), (right / 10, False)):
        run = {"result": {"charts": [{"table": answer(factor).to_dict("records")}]}}
        assert (score_numeric(BY_ID[case_id], run, TOLERANCE)[0] == 1.0) is passes


def test_metadata_describes_every_column():
    for filename, details in METADATA.items():
        assert list(read(filename)) == list(details["columns"])
