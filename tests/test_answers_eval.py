"""The answers-v1 fixture matches its generator and pandas, and hides its extremes after row 8."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_eval_data_answers import write_bundle
from scripts.run_evals import load_suite, score_answer, score_numeric

SUITE = Path("evals/fixtures/answers-v1")
CASES, _, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}


def read(name):
    return pd.read_csv(SUITE / name)


def growth():
    frame = read("studio_revenue.csv")
    return frame.assign(growth_percent=frame.revenue.pct_change() * 100)


ANSWERS = {
    "visitors_by_month": lambda: read("museum_visits.csv").groupby("month").visitors.sum().rename(
        "total_visitors").reset_index(),
    "revenue_growth_by_month": growth,
    "score_by_course": lambda: read("course_scores.csv").groupby("course").score.mean().rename(
        "avg_score").reset_index(),
    "tied_shelves": lambda: read("shelf_stock.csv").groupby("shelf").qty.sum().rename(
        "total_qty").reset_index(),
}


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "answers-v1")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "answers-v1").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


@pytest.mark.parametrize("case_id", ANSWERS)
def test_pandas_agrees_and_the_extremes_come_after_row_8(case_id):
    frame = ANSWERS[case_id]()
    run = {"result": {"charts": [{"table": frame.to_dict("records")}]}}
    assert score_numeric(BY_ID[case_id], run, TOLERANCE) == (1.0, [])
    values = frame.iloc[:, -1]
    assert values.idxmax() >= 8 and values.idxmin() >= 8


@pytest.mark.parametrize(("case_id", "answer", "right"), [
    ("visitors_by_month", "人數最多的是 2025-04（3,420 人），最少的是 2025-02（1,890 人）。", True),
    ("visitors_by_month", "2025年4月參觀人數最多，2025 年 2 月最少。", True),
    ("visitors_by_month", "- 最多：2025-04，3420 人\n- 最少：2025-02，1890 人", True),
    ("visitors_by_month", "人數最多的是 2025-02，最少的是 2025-04。", False),
    ("visitors_by_month", "2025-02 最多，2025-04 最少。", False),
    ("visitors_by_month", "2025-04：3420\n2025-02：1890\n最多的是 2024-07，最少的是 2024-01。", False),
    ("revenue_growth_by_month", "成長率最高為 2024-12 的 40%；最低為 2024-11 的 -20%。", True),
    ("revenue_growth_by_month", "成長率最高為 2024-02 的 5%；最低為 2024-04 的 -2.49%。", False),
    ("score_by_course", "C11 的平均最高（91 分），C10 最低（68 分）。", True),
    ("score_by_course", "平均最高的是 C06，最低的是 C03。", False),
    ("tied_shelves", "庫存最多的是 S09 與 S11，並列 88 件。", True),
    ("tied_shelves", "庫存最多的是 S09（88 件）。", False),
])
def test_only_the_right_extremes_pass(case_id, answer, right):
    assert (score_answer(BY_ID[case_id], {"result": {"answer": answer}})[0] == 1) is right
