"""The dates-v1 fixture matches its generator, pandas agrees, and the other day order fails."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_dates import write_bundle
from scripts.run_evals import load_suite, score_numeric

SUITE = Path("evals/fixtures/dates-v1")
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}
DAY_FIRST, MONTH_FIRST = "%d/%m/%Y", "%m/%d/%Y"


def read(name):
    return pd.read_csv(SUITE / name)


def monthly(name, column, output, value, date_format):
    frame = read(name)
    frame["month"] = pd.to_datetime(frame[column], format=date_format, errors="coerce").dt.strftime("%Y-%m")
    return frame.groupby("month")[value].sum().rename(output).reset_index()


def signups(date_format):
    frame = read("course_signups.csv")
    dates = pd.to_datetime(frame.signup_date, format=date_format)
    april = frame[(dates.dt.year == 2025) & (dates.dt.month == 4)]
    return april.groupby("course").agg(signups=("fee", "size"), total_fee=("fee", "sum")).reset_index()


def visits(date_format):
    frame = read("gym_visits.csv")
    frame["month"] = pd.to_datetime(frame.visit_time, format=f"{date_format} %H:%M").dt.strftime("%Y-%m")
    return frame.groupby("month").agg(visits=("minutes", "size"), total_minutes=("minutes", "sum")).reset_index()


# case -> (answer for one day order, the right order, the wrong order)
ANSWERS = {
    "day_first_in_question": (
        lambda order: monthly("deliveries.csv", "delivery_date", "total_fee", "fee", order),
        DAY_FIRST, MONTH_FIRST),
    "day_first_in_description": (signups, DAY_FIRST, MONTH_FIRST),
    "day_first_shown_by_data": (
        lambda order: monthly("repair_orders.csv", "order_date", "total_cost", "cost", order),
        DAY_FIRST, MONTH_FIRST),
    "month_first_in_description": (
        lambda order: monthly("us_store_orders.csv", "order_date", "total_amount", "amount", order),
        MONTH_FIRST, DAY_FIRST),
    "iso_dates": (
        lambda order: monthly("member_payments.csv", "payment_date", "total_amount", "amount", order),
        "%Y-%m-%d", "%Y-%d-%m"),
    "undated_shipments": (
        lambda text: read("shipments.csv").query("ship_date == @text"), "待確認", "2025-07-01"),
    "day_first_with_time": (visits, DAY_FIRST, MONTH_FIRST),
}


def score(case_id, frame):
    run = {"result": {"charts": [{"table": frame.to_dict("records")}]}}
    return score_numeric(BY_ID[case_id], run, TOLERANCE)


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "dates-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "dates-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


@pytest.mark.parametrize("case_id", ANSWERS)
def test_golden_matches_pandas_and_the_other_reading_fails(case_id):
    answer, right, wrong = ANSWERS[case_id]
    assert score(case_id, answer(right)) == (1.0, [])
    assert score(case_id, answer(wrong))[0] < 1


def test_the_unknown_order_really_is_unknown():
    dates = read("invoices.csv").invoice_date
    readings = [pd.to_datetime(dates, format=order) for order in (DAY_FIRST, MONTH_FIRST)]
    assert all(reading.dt.year.eq(2025).all() for reading in readings)
    assert not readings[0].equals(readings[1])
    assert set(BY_ID) - set(ANSWERS) == {"day_order_unknown"}


def test_metadata_describes_every_column():
    for filename, details in METADATA.items():
        assert list(read(filename)) == list(details["columns"])
