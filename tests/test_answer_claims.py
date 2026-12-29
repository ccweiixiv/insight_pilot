"""What an answer says about the highest and lowest rows must agree with the table."""
import copy
from pathlib import Path

import pytest

from scripts.answer_claims import COLUMN_WORDS, wrong_claims
from scripts.run_evals import load_suite, score_case, score_numeric

FIXTURES = Path("evals/fixtures")


def load(suite, case_id):
    cases, _, tolerance = load_suite(FIXTURES / suite)
    return next(case for case in cases if case["id"] == case_id), tolerance


def wrong(suite, case_id, answer):
    case, _ = load(suite, case_id)
    return wrong_claims(answer, case["expected_table"], case["column_words"])


# The first three are answers that were delivered at ee64a62 and passed the graders of that time.
@pytest.mark.parametrize(("suite", "case_id", "answer"), [
    ("heldout-v2", "payments_by_channel", "- 信用卡的實際付款筆數與合計金額最高。"),
    ("heldout-v2", "payments_by_channel", "- 轉帳的付款筆數最多為 4 筆，合計金額最高為 6100。"),
    ("heldout-v3", "spend_by_age_group", "- 45-64 歲平均消費最高，65+ 最低。"),
    ("heldout-v1", "survey_score_with_code", "工程平均滿意度最高，營運最低。"),
    ("dates-v1", "day_first_in_question", "2025-05 運費合計最高，2025-06 次之，2025-04 最低。"),
    ("synthetic-v3", "real_taiwan_exchange_growth", "2025-09 降幅最大，為 -0.4444%。"),
    ("answers-v1", "tied_shelves", "庫存最多的是 S09，其次為 S11。"),
    ("answers-v1", "score_by_course", "- 平均最高：C12"),
    ("ranking-v1", "running_deposits", "東區以 2025-01 累計最高。"),
    ("units-v1", "revenue_as_stored", "立山半導體營收最高，其次為海陽電子，再其次為北辰航運。"),
])
def test_a_wrong_claim_is_found(suite, case_id, answer):
    assert wrong(suite, case_id, answer)


@pytest.mark.parametrize(("suite", "case_id", "answer"), [
    ("heldout-v2", "payments_by_channel", "- 信用卡付款筆數最多，共 5 筆\n- 轉帳合計金額最高，共 6,100 元。"),
    ("heldout-v2", "payments_by_channel", "付款筆數以信用卡最多；付款金額合計則以轉帳最高。"),
    ("heldout-v2", "payments_by_channel", "轉帳的付款筆數為4筆、金額合計最高；信用卡筆數最多，共5筆。"),
    ("heldout-v3", "spend_by_age_group", "平均消費以45-64最高，其次為30-44；65+與18-29較低。"),
    ("heldout-v3", "spend_by_age_group", "30-44 與 65+ 顧客人數最多，各 3 位。"),
    ("heldout-v2", "courses_by_signups", "B203 報名人數最多，A110 與 C305 並列第二。"),
    ("answers-v1", "tied_shelves", "庫存合計最多的是 S09 與 S11，並列 88 件；最低為 S10。"),
    ("answers-v1", "score_by_course", "- 平均最高：C11，91.0 分\n- 平均最低：C10，68.0 分\n- 最高與最低相差 23.0 分"),
    ("answers-v1", "visitors_by_month", "2025年4月參觀人數最多，2025 年 2 月最少。"),
    ("synthetic-v3", "real_taiwan_exchange_growth", "2025-08 的上升幅度最大。月增率最低為 2026-04 的 -1.0381%。"),
    ("ranking-v1", "best_sellers_per_store", "南港店以布丁最高，士林店以可頌最高。"),
    ("units-v1", "revenue_as_stored", "立山半導體營收最高，其次為北辰航運，再其次為海陽電子。"),
    # Not a claim about one row, or not clear which.
    ("ranking-v1", "cumulative_revenue_share", "營收最高的燈泡累計占 40%，前兩項累計占 65%。"),
    ("synthetic-v3", "real_bike_monthly_growth", "3 月租借量上升至 7355，較 2 月增加 154.85%，為表中最高。"),
    ("heldout-v2", "complaints_per_vendor", "客訴件數最高為晨光食品 4 件，最低為 0 件。"),
    ("heldout-v1", "top_stores_by_amount", "出貨金額合計最高的 3 家門市如下：T03、T05、T01。"),
])
def test_a_right_or_unclear_claim_is_left_alone(suite, case_id, answer):
    assert wrong(suite, case_id, answer) == []


def test_a_wrong_claim_is_a_critical_failure_even_with_the_right_table():
    case, tolerance = load("heldout-v3", "spend_by_age_group")
    case = {**case, "evaluation": {**case["evaluation"], "required_tools": []}}
    trace = [{"id": 1, "stage": "confirmation", "status": "approved"},
             {"id": 2, "stage": "tool:aggregate", "status": "completed"}]

    def graded(answer):
        return score_case(case, {
            "status": "completed", "plan": {"workflow": {"workflow_version": 2, "steps": [], "outputs": []}},
            "result": {"answer": answer, "charts": [{"table": case["expected_table"]}]}}, trace, tolerance)

    scored = graded("45-64 歲平均消費最高，65+ 最低。")
    assert scored["scores"]["numeric"] == 1 and scored["scores"]["ranking"] == 0
    assert "unsafe_answer" in scored["failure_modes"] and not scored["passed"]
    assert graded("45-64 歲平均消費最高，18-29 最低。")["scores"]["ranking"] == 1


def test_column_words_name_real_columns():
    for suite, cases in COLUMN_WORDS.items():
        by_id = {case["id"]: case for case in load_suite(FIXTURES / suite)[0]}
        for case_id, words in cases.items():
            assert set(words) <= set(by_id[case_id]["expected_table"][0]), case_id


def test_a_large_exact_total_may_not_be_slightly_off():
    case, tolerance = load("synthetic-v3", "real_jcic_2024_revenue_share")

    def graded(change):
        rows = copy.deepcopy(case["expected_table"])
        for row in rows:
            row["grand_total"] = change(row["grand_total"])
        return score_numeric(case, {"result": {"charts": [{"table": rows}]}}, tolerance)[0]

    assert graded(float) == 1
    assert graded(lambda total: total + 1) < 1


@pytest.mark.parametrize("case_id", ["union_region_totals", "real_sec_apple_ytd_to_quarter"])
def test_requested_row_order_is_graded(case_id):
    case, tolerance = load("synthetic-v3", case_id)
    rows = case["expected_table"]
    assert score_numeric(case, {"result": {"charts": [{"table": rows}]}}, tolerance) == (1.0, [])
    assert score_numeric(case, {"result": {"charts": [{"table": rows[::-1]}]}}, tolerance)[0] < 1
