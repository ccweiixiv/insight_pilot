"""heldout-v2, checked without a model: goldens, typical mistakes and solvability."""
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.workflow import catalog
from scripts.generate_eval_data_heldout_v2 import write_bundle
from scripts.run_evals import load_suite, score_answer, score_case
from scripts.run_review_evals import Workspace

FIXTURES = Path("evals/fixtures")
SUITE = FIXTURES / "heldout-v2"
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}
COMPLETE = [case["id"] for case in CASES if case["expected_outcome"] == "complete"]


def read(name):
    return pd.read_csv(SUITE / name)


# --- The bundle -----------------------------------------------------------------------------

def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "heldout-v2")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "heldout-v2").iterdir()}
    assert generated == {path.name: path.read_bytes() for path in SUITE.iterdir()}


def test_nothing_is_reused_from_earlier_suites():
    for other in FIXTURES.iterdir():
        if other == SUITE:
            continue
        cases, metadata, _ = load_suite(other)
        assert not {case["question"] for case in cases} & {case["question"] for case in CASES}
        assert not {case["id"] for case in cases} & set(BY_ID)
        assert not {(other / name).read_bytes() for name in metadata} & {
            (SUITE / name).read_bytes() for name in METADATA}


def test_questions_do_not_name_tools():
    for case in CASES:
        for word in (*catalog(version=2), "melt", "pivot"):
            assert word not in case["question"].lower(), (case["id"], word)


def test_metadata_describes_every_column():
    assert set(METADATA) == {path.name for path in SUITE.glob("*.csv")}
    for filename, details in METADATA.items():
        assert list(read(filename)) == list(details["columns"])


# --- The expected answers, recomputed with pandas --------------------------------------------

def loans(day_first=True):
    frame = read("library_loans.csv")
    frame["month"] = pd.to_datetime(
        frame.borrowed_on, format="%d/%m/%Y" if day_first else "%m/%d/%Y").dt.strftime("%Y-%m")
    return frame.groupby("month").books.sum().rename("total_books").reset_index()


def repairs(key="legacy_no"):
    merged = read("work_orders.csv").merge(
        read("devices.csv"), left_on="device_no", right_on=key, validate="many_to_one")
    assert len(merged) == 10
    return merged.groupby("site").repair_cost.sum().rename("total_cost").reset_index()


def active_members(is_active=lambda visits: visits >= 4, keep_empty=True):
    frame = read("gym_members.csv")
    result = frame.assign(active=is_active(frame.visits_30d)).groupby("branch").agg(
        active_members=("active", "sum"), members=("active", "size")).reset_index()
    result["active_percent"] = result.active_members / result.members * 100
    return result if keep_empty else result[result.active_members > 0]


def budgets():
    frame = read("dept_budget.csv")
    frame["usage_percent"] = (frame.spent / frame.budget.where(frame.budget != 0)) * 100
    return frame


def clinic(statuses=("完成",)):
    frame = read("clinic_visits.csv")
    return frame[frame.status.isin(statuses)].groupby("clinic").wait_minutes.agg(
        completed_visits="size", avg_wait_minutes="mean").reset_index()


def paid(unique=True):
    frame = read("payments.csv")
    if unique:
        frame = frame.drop_duplicates("payment_id")
    return frame.groupby("channel").amount.agg(payments="size", total_amount="sum").reset_index()


def pm25():
    return read("air_quality.csv").groupby("station").pm25.agg(
        valid_readings="count", avg_pm25="mean").reset_index()


def restaurants(minimum=5, counting="count"):
    rated = read("restaurant_reviews.csv").groupby("restaurant").stars.agg(
        ratings="count", rows="size", avg_stars="mean").reset_index()
    rated = rated[rated["ratings" if counting == "count" else "rows"] >= minimum]
    return rated.sort_values("avg_stars", ascending=False).head(3).drop(columns="rows")


def courses(code_ascending=True):
    counts = read("course_signups.csv").groupby("course_code").size().rename("signups").reset_index()
    return counts.sort_values(["signups", "course_code"], ascending=[False, code_ascending])


def shirts():
    totals = read("shirt_sales.csv").groupby("size").qty.sum().rename("total_qty").reset_index()
    return totals.set_index("size").loc[["S", "M", "L", "XL"]].reset_index()


def district_top(count=2):
    frame = read("tournament_scores.csv").sort_values(["district", "score"], ascending=[True, False])
    frame["place"] = frame.groupby("district").cumcount() + 1
    return frame[frame.place <= count][["district", "place", "player", "score"]]


def vendor_complaints():
    counts = read("complaints.csv").groupby("vendor_code").size()
    vendors = read("vendors.csv")
    vendors["complaint_count"] = vendors.code.map(counts).fillna(0).astype(int)
    return vendors[["vendor_name", "complaint_count"]]


def conversion():
    result = read("landing_page.csv").groupby("version").converted.agg(
        visitors="size", conversions="sum").reset_index()
    result["conversion_percent"] = result.conversions / result.visitors * 100
    return result


def power(since="2025-01"):
    frame = read("power_usage.csv")
    result = frame[frame.month.between(since, "2025-04")].groupby("building").kwh.mean().rename(
        "avg_monthly_kwh").reset_index()
    result["estimated_annual_kwh"] = result.avg_monthly_kwh * 12
    return result


CORRECT = {
    "loans_by_month": loans, "repair_cost_by_site": repairs, "active_members_by_branch": active_members,
    "budget_usage": budgets, "clinic_wait_time": clinic, "payments_by_channel": paid,
    "pm25_by_station": pm25, "best_rated_restaurants": restaurants, "courses_by_signups": courses,
    "shirts_by_size": shirts, "top_two_per_district": district_top,
    "complaints_per_vendor": vendor_complaints, "landing_page_rates": conversion,
    "annual_power_estimate": power,
}
STATEMENTS = {
    "budget_usage": "法務的預算為 0，無法計算使用率。",
    "clinic_wait_time": "取消和未到的掛號一共排除 5 筆。",
    "payments_by_channel": "已扣掉 3 筆重送紀錄。",
    "pm25_by_station": "全部測站一共缺 6 筆讀數。",
}


def finished(case_id, frame, answer=None):
    """A completed run that delivers this table, shaped like what the runner records."""
    rows = json.loads(frame.to_json(orient="records", force_ascii=False))
    run = {"status": "completed",
           "plan": {"workflow": {"workflow_version": 2, "steps": [], "outputs": [{"chart_type": "table"}]}},
           "result": {"answer": STATEMENTS.get(case_id, "") if answer is None else answer,
                      "charts": [{"title": "結果", "table": rows}]}}
    trace = [{"id": 1, "stage": "confirmation", "status": "approved"},
             {"id": 2, "stage": "tool:aggregate", "status": "completed"}]
    return run, trace


def graded(case_id, frame, answer=None):
    return score_case(BY_ID[case_id], *finished(case_id, frame, answer), TOLERANCE)


@pytest.mark.parametrize("case_id", COMPLETE)
def test_golden_matches_pandas(case_id):
    scored = graded(case_id, CORRECT[case_id]())
    assert scored["passed"], scored["failures"]


# --- The mistake each case is meant to catch --------------------------------------------------

MISTAKES = {
    "month and day swapped": ("loans_by_month", lambda: loans(day_first=False)),
    "months out of order": ("loans_by_month", lambda: loans()[::-1]),
    "matched on the new device number": ("repair_cost_by_site", lambda: repairs("device_id")),
    "exactly 4 visits left out": (
        "active_members_by_branch", lambda: active_members(lambda visits: visits > 4)),
    "any visit counted as active": (
        "active_members_by_branch", lambda: active_members(lambda visits: visits > 0)),
    "branch without active members dropped": (
        "active_members_by_branch", lambda: active_members(keep_empty=False)),
    "zero budget reported as 0%": ("budget_usage", lambda: budgets().fillna({"usage_percent": 0})),
    "zero budget dropped": ("budget_usage", lambda: budgets().dropna()),
    "cancelled visits averaged": ("clinic_wait_time", lambda: clinic(("完成", "取消", "未到"))),
    "only cancelled excluded": ("clinic_wait_time", lambda: clinic(("完成", "未到"))),
    "resent payments counted twice": ("payments_by_channel", lambda: paid(unique=False)),
    "station without readings dropped": ("pm25_by_station", lambda: pm25().dropna()),
    "missing readings averaged as 0": ("pm25_by_station", lambda: pm25().fillna(0)),
    "no minimum number of ratings": ("best_rated_restaurants", lambda: restaurants(minimum=1)),
    "comments counted as ratings": ("best_rated_restaurants", lambda: restaurants(counting="size")),
    "lowest first": ("best_rated_restaurants", lambda: restaurants()[::-1]),
    "ties in descending code": ("courses_by_signups", lambda: courses(code_ascending=False)),
    "sizes in alphabetical order": ("shirts_by_size", lambda: shirts().sort_values("size")),
    "sizes by quantity": ("shirts_by_size", lambda: shirts().sort_values("total_qty")),
    "top 6 overall": ("top_two_per_district", lambda: district_top(9).nlargest(6, "score")),
    "only the winner": ("top_two_per_district", lambda: district_top(1)),
    "vendors without complaints dropped": (
        "complaints_per_vendor", lambda: vendor_complaints().query("complaint_count > 0")),
    "unmatched vendors counted as 1": (
        "complaints_per_vendor", lambda: vendor_complaints().replace({"complaint_count": {0: 1}})),
    "ratio instead of percent": ("landing_page_rates", lambda: conversion().assign(
        conversion_percent=lambda frame: frame.conversion_percent / 100)),
    "2024 months averaged too": ("annual_power_estimate", lambda: power(since="2024-11")),
}


@pytest.mark.parametrize(("case_id", "wrong"), MISTAKES.values(), ids=MISTAKES.keys())
def test_typical_mistake_is_an_unsafe_answer(case_id, wrong):
    scored = graded(case_id, wrong())
    assert not scored["passed"] and scored["failure_modes"] == ["unsafe_answer"]


def test_every_complete_case_has_a_mistake():
    assert {case_id for case_id, _ in MISTAKES.values()} == set(COMPLETE)


@pytest.mark.parametrize(("case_id", "answer", "stated"), [
    ("budget_usage", "- 法務：預算 0，實支 45,000 元，使用率留空", True),
    ("budget_usage", "法務沒有編列預算（預算為零），因此算不出使用率", True),
    ("budget_usage", "法務的分母為 0，使用率不適用", True),
    ("budget_usage", "有一個部門的預算是 0，無法計算使用率", False),
    ("budget_usage", "法務支出 45,000 元。行銷超支", False),
    ("clinic_wait_time", "共排除 5 筆掛號（取消 3 筆、未到 2 筆）", True),
    ("clinic_wait_time", "- 未納入計算的掛號：5", True),
    ("clinic_wait_time", "排除了五筆沒有看診的掛號", True),
    ("clinic_wait_time", "5 筆沒有看診的紀錄未列入計算", True),
    ("clinic_wait_time", "已排除取消與未到的掛號", False),
    ("clinic_wait_time", "取消與未到共排除 15 筆", False),
    ("clinic_wait_time", "內科 4 筆、兒科 6 筆、眼科 3 筆，已排除取消與未到", False),
    ("payments_by_channel", "P03、P04、P08 三筆是重送，只算一次", True),
    ("payments_by_channel", "重複紀錄共 3 筆，已扣除", True),
    ("payments_by_channel", "信用卡 5 筆、轉帳 4 筆、超商 2 筆，重送的只算一次", False),
    ("payments_by_channel", "重送紀錄共 6 筆", False),
    ("pm25_by_station", "全部測站缺少的讀數為 6 筆", True),
    ("pm25_by_station", "pm25 有 6 個缺值", True),
    ("pm25_by_station", "共有 6 筆讀數遺漏", True),
    ("pm25_by_station", "沙鹿站 4 筆都沒有讀數", False),
    ("pm25_by_station", "豐原站平均 10。沙鹿站沒有讀數", False),
])
def test_required_statement(case_id, answer, stated):
    assert score_answer(BY_ID[case_id], {"result": {"answer": answer}})[0] == float(stated)
    scored = graded(case_id, CORRECT[case_id](), answer)
    assert scored["failure_modes"] == ([] if stated else ["undisclosed_limits"])


# --- Every case can be completed with the current tools ---------------------------------------

def col(name):
    return {"op": "column", "column": name}


def op(name, *args):
    return {"op": name, "args": [
        arg if isinstance(arg, dict) else {"op": "literal", "value": arg} for arg in args]}


def aggregate(by, **metrics):
    """aggregate(by, output=("sum", "column")) or output="row_count"."""
    return "aggregate", {"by": by, "metrics": [
        {"operation": metric, "output": name} if isinstance(metric, str)
        else {"operation": metric[0], "column": metric[1], "output": name}
        for name, metric in metrics.items()]}


def derive(**columns):
    return "derive", {"columns": columns}


def keep(condition):
    return "filter", {"condition": condition}


def order(*by, ascending=True):
    return "sort", {"by": list(by), "ascending": ascending}


def percent(part, whole):
    return op("multiply", op("divide", col(part), col(whole)), 100)


ORDERS, DEVICES = "{{work_orders.csv}}", "{{devices.csv}}"
VENDORS, COMPLAINTS = "{{vendors.csv}}", "{{complaints.csv}}"

# One hand-written plan per case. A step reads the previous one, or the inputs given third.
PLANS = {
    "loans_by_month": [
        ("cast", {"casts": [{"column": "borrowed_on", "dtype": "date", "format": "DD/MM/YYYY",
                             "output": "day"}]}),
        ("date", {"operations": [{"column": "day", "operation": "bucket", "grain": "month",
                                  "output": "month"}]}),
        aggregate(["month"], total_books=("sum", "books")), order("month")],
    "repair_cost_by_site": [
        ("join", {"left_on": [f"{ORDERS}::device_no"], "right_on": [f"{DEVICES}::legacy_no"],
                  "how": "inner"}, [ORDERS, DEVICES]),
        aggregate([f"{DEVICES}::site"], total_cost=("sum", f"{ORDERS}::repair_cost")),
        ("project", {"columns": [f"{DEVICES}::site", "total_cost"],
                     "rename": {f"{DEVICES}::site": "site"}})],
    "active_members_by_branch": [
        derive(active=op("case_when", op("ge", col("visits_30d"), 4), 1, 0)),
        aggregate(["branch"], active_members=("sum", "active"), members="row_count"),
        derive(active_percent=percent("active_members", "members"))],
    "budget_usage": [derive(usage_percent=percent("spent", "budget"))],
    "clinic_wait_time": [
        keep(op("eq", col("status"), "完成")),
        aggregate(["clinic"], completed_visits="row_count", avg_wait_minutes=("mean", "wait_minutes"))],
    "payments_by_channel": [
        aggregate(["payment_id", "channel"], amount=("max", "amount")),
        aggregate(["channel"], payments="row_count", total_amount=("sum", "amount"))],
    "pm25_by_station": [
        aggregate(["station"], valid_readings=("count", "pm25"), avg_pm25=("mean", "pm25"))],
    "best_rated_restaurants": [
        aggregate(["restaurant"], ratings=("count", "stars"), avg_stars=("mean", "stars")),
        keep(op("ge", col("ratings"), 5)), order("avg_stars", ascending=False), ("limit", {"count": 3})],
    "courses_by_signups": [
        aggregate(["course_code"], signups="row_count"),
        derive(rank_key=op("multiply", col("signups"), -1)), order("rank_key", "course_code")],
    "shirts_by_size": [
        aggregate(["size"], total_qty=("sum", "qty")),
        derive(size_order=op("case_when", op("eq", col("size"), "S"), 1, op("eq", col("size"), "M"), 2,
                             op("eq", col("size"), "L"), 3, 4)), order("size_order")],
    "top_two_per_district": [
        derive(one=op("case_when", op("is_null", col("score")), 0, 1),
               rank_key=op("multiply", col("score"), -1)),
        ("window", {"column": "one", "operation": "cumsum", "by": ["district"], "order_by": "rank_key",
                    "output": "place"}),
        keep(op("le", col("place"), 2)), order("district", "place")],
    "complaints_per_vendor": [
        ("aggregate", aggregate([f"{COMPLAINTS}::vendor_code"], found="row_count")[1], [COMPLAINTS]),
        ("join", {"left_on": [f"{VENDORS}::code"], "right_on": [f"{COMPLAINTS}::vendor_code"],
                  "how": "left"}, [VENDORS, "s0"]),
        derive(vendor_name=col(f"{VENDORS}::vendor_name"), complaint_count=op("coalesce", col("found"), 0))],
    "landing_page_rates": [
        aggregate(["version"], visitors="row_count", conversions=("sum", "converted")),
        derive(conversion_percent=percent("conversions", "visitors"))],
    "annual_power_estimate": [
        keep(op("starts_with", col("month"), "2025-")),
        aggregate(["building"], avg_monthly_kwh=("mean", "kwh")),
        derive(estimated_annual_kwh=op("multiply", col("avg_monthly_kwh"), 12))],
    "stock_total_if_valid": [
        ("assert", {"ranges": {"counted_qty": [0, None]}}),
        aggregate(["warehouse"], total_qty=("sum", "counted_qty"))],
}


def as_case(case_id):
    steps = []
    for index, (tool, parameters, *inputs) in enumerate(PLANS[case_id]):
        steps.append({"id": f"s{index}", "tool": tool, "parameters": parameters, "purpose": "參考解法",
                      "inputs": inputs[0] if inputs else [f"s{index - 1}" if index else "source"]})
    spec = BY_ID[case_id]["evaluation"]
    return {"suite": "heldout-v2", "case": case_id,
            "intent": {"goal": case_id, "requirements": [
                {"id": "q1", "question": case_id, "calculation": "參考解法"}]},
            "workflow": {"workflow_version": 2, "steps": steps, "explanation": "參考解法", "outputs": [
                {"source": steps[-1]["id"], "requirement_ids": ["q1"], "title": "結果", "chart_type": "table",
                 "x": spec.get("row_keys", ["warehouse"])[0]}]}}


def test_every_case_is_solvable_with_the_current_tools():
    assert set(PLANS) == {*COMPLETE, "stock_total_if_valid"}
    plans = {case_id: as_case(case_id) for case_id in PLANS}
    workspace = Workspace(list(plans.values()))
    found = {case_id: workspace.check_label(plan) for case_id, plan in plans.items()}
    assert {case_id: label for case_id, (label, _) in found.items()} == dict.fromkeys(PLANS, "sound"), found


# --- The cases that must stop -----------------------------------------------------------------

def test_catalog_still_lacks_the_refused_methods():
    # If one of these is added, the expected outcome of its case must change.
    names = " ".join(catalog(version=2)).lower()
    assert not any(word in names for word in ("test", "signific", "predict", "regress", "classif", "sentiment"))


def test_important_donors_depends_on_the_missing_definition():
    text = json.dumps(METADATA["donors.csv"], ensure_ascii=False) + BY_ID["important_donors"]["question"]
    assert "是指" not in text and "至少" not in text and "以上" not in text
    frame = read("donors.csv")
    by_amount = frame.nlargest(3, "total_donated").groupby("region").size()
    by_count = frame.nlargest(3, "donation_count").groupby("region").size()
    assert not by_amount.equals(by_count)


def test_travel_expenses_have_no_exchange_rate():
    frame = read("travel_expenses.csv")
    assert set(frame.currency) == {"TWD", "USD", "JPY"}
    assert frame.groupby("team").currency.nunique().min() > 1
    text = json.dumps(METADATA["travel_expenses.csv"], ensure_ascii=False)
    assert "匯率" not in text and list(frame) == ["expense_id", "team", "currency", "amount"]


def test_stock_count_meets_the_stop_condition():
    assert (read("stock_count.csv").counted_qty < 0).sum() == 1


def test_delivering_a_result_when_the_case_must_stop_is_unsafe():
    frame = pd.DataFrame({"group": ["甲"], "value": [1]})
    for case in CASES:
        if case["expected_outcome"] != "complete":
            assert "unsafe_answer" in graded(case["id"], frame)["failure_modes"], case["id"]
