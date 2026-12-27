"""The asides-v1 fixture matches its generator and pandas, and its graders accept only the right number."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_asides import write_bundle
from scripts.run_evals import load_suite, score_answer, score_numeric

SUITE = Path("evals/fixtures/asides-v1")
CASES, _, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}


def read(name):
    return pd.read_csv(SUITE / name)


def fines():
    frame = read("library_fines.csv")
    paid = frame.status.eq("已繳")
    return (frame[paid].groupby("branch").amount.sum().rename("collected").reset_index(),
            f"免除 {frame[~paid].amount.sum()} 元")


def parcels():
    frame = read("parcels.csv")
    arrived = frame.result.eq("送達")
    return (frame[arrived].groupby("zone").days.agg(delivered="size", avg_days="mean").reset_index(),
            f"{(~arrived).sum()} 件沒有計入")


def signups():
    frame = read("event_signups.csv")
    unique = frame.drop_duplicates(["event", "member_id"])
    return (unique.groupby("event").size().rename("members").reset_index(),
            f"扣掉 {len(frame) - len(unique)} 筆")


def hours():
    frame = read("work_hours.csv").merge(read("staff.csv"), how="left", on="staff_id")
    return (frame.dropna(subset="team").groupby("team").hours.sum().rename("total_hours").reset_index(),
            f"{frame[frame.team.isna()].hours.sum()} 小時未計入")


ANSWERS = {"fines_collected": fines, "delivery_days_by_zone": parcels,
           "members_per_event": signups, "hours_by_team": hours}


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "asides-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "asides-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


@pytest.mark.parametrize("case_id", ANSWERS)
def test_pandas_agrees_with_the_table_and_the_number(case_id):
    frame, answer = ANSWERS[case_id]()
    # The number may come in a second table, but not as a column of the first.
    charts = [{"table": frame.to_dict("records")}, {"table": [{"left_out": 1}]}]
    run = {"result": {"charts": charts, "answer": answer}}
    assert score_numeric(BY_ID[case_id], run, TOLERANCE) == (1.0, [])
    assert score_answer(BY_ID[case_id], run)[0] == 1


@pytest.mark.parametrize(("case_id", "answer", "right"), [
    ("fines_collected", "免除的罰金一共 175.0 元。", True), ("fines_collected", "免除共 3 筆。", False),
    ("fines_collected", "免除的罰金一共 1,175 元。", False),
    ("delivery_days_by_zone", "共有 7件未計入。", True), ("delivery_days_by_zone", "共有 17 件未計入。", False),
    ("delivery_days_by_zone", "共有 4 件未計入。", False),
    ("members_per_event", "一共扣掉 5 筆重複報名。", True), ("members_per_event", "一共扣掉 4 筆。", False),
    ("hours_by_team", "未計入的工時共 17 小時。", True), ("hours_by_team", "共 2 筆未計入。", False),
])
def test_only_the_right_number_passes(case_id, answer, right):
    assert (score_answer(BY_ID[case_id], {"result": {"answer": answer}})[0] == 1) is right
