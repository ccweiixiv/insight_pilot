"""The followups-v1 fixture matches its generator and pandas, and reading the chat wrongly gives another answer."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_followups import write_bundle
from scripts.run_evals import load_suite, score_numeric

SUITE = Path("evals/fixtures/followups-v1")
CASES, _, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}
CLASSES, ORDERS = pd.read_csv(SUITE / "fitness_classes.csv"), pd.read_csv(SUITE / "repair_orders.csv")


def grown(frame):
    return pd.DataFrame({"grown_classes": [int((frame.signups > frame.last_year_signups).sum())]})


def hours(frame):
    return frame[frame.category.eq("電腦")].groupby("shop").hours.mean().dropna().rename("avg_hours").reset_index()


def share(frame, pool):
    done = int((frame.category.eq("電腦") & frame.status.eq("完工")).sum())
    return pd.DataFrame({"completed": [done], "orders": [len(pool)], "percent": [done / len(pool) * 100]})


def per(frame, by, column, how, name):
    return frame.groupby(by)[column].agg(how).rename(name).reset_index()


computers = ORDERS[ORDERS.category.eq("電腦")]
top = ORDERS.groupby("shop").cost.sum().nlargest(3).index
hsinchu, kaohsiung = CLASSES[CLASSES.city.eq("新竹")], CLASSES[CLASSES.city.eq("高雄")]
yoga, weights = CLASSES[CLASSES.type.eq("瑜珈")], CLASSES[CLASSES.type.eq("重訓")]
phones = ORDERS[ORDERS.category.eq("手機")]
# case: (right answer, answer of a run that dropped or kept the wrong condition)
ANSWERS = {
    "other_measure": (per(hsinchu, "type", "fee", "mean", "avg_fee"), per(CLASSES, "type", "fee", "mean", "avg_fee")),
    "other_method": (grown(yoga), grown(CLASSES)),
    "swap_one_condition": (hours(ORDERS[ORDERS.status.eq("完工")]), hours(ORDERS)),
    "wider_denominator": (share(ORDERS, computers), share(ORDERS, ORDERS)),
    "rows_of_the_answer": (per(ORDERS[ORDERS.shop.isin(top)], "shop", "order_no", "size", "orders"),
                           per(ORDERS, "shop", "order_no", "size", "orders")),
    "after_two_questions": (per(kaohsiung, "type", "signups", "mean", "avg_signups"),
                           per(CLASSES, "type", "signups", "mean", "avg_signups")),
    "whole_table_named": (pd.DataFrame({"classes": [len(CLASSES)]}), pd.DataFrame({"classes": [len(hsinchu)]})),
    "drop_one_condition": (per(CLASSES, "type", "signups", "sum", "total_signups"),
                           per(hsinchu, "type", "signups", "sum", "total_signups")),
    "new_topic": (per(weights, "city", "fee", "mean", "avg_fee"),
                  per(weights[weights.growth_percent.notna()], "city", "fee", "mean", "avg_fee")),
    "new_topic_all_rows": (per(ORDERS, "status", "order_no", "size", "orders"),
                           per(phones, "status", "order_no", "size", "orders")),
}


def graded(case_id, frame):
    return score_numeric(BY_ID[case_id], {"result": {"charts": [{"table": frame.to_dict("records")}]}}, TOLERANCE)


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "followups-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "followups-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir() if path.name != "earlier_runs.json"}


@pytest.mark.parametrize("case_id", BY_ID)
def test_only_the_right_reading_of_the_chat_passes(case_id):
    right, wrong = ANSWERS[case_id]
    assert graded(case_id, right) == (1.0, [])
    assert graded(case_id, wrong)[0] < 1


def test_every_case_follows_recorded_runs():
    for case in CASES:
        assert case["earlier_questions"] and "column_words" in case
        for run in case["earlier_runs"]:
            assert run["intent"]["requirements"] and run["answer"]
