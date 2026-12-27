"""heldout-v3, checked without a model: goldens, typical mistakes and solvability."""
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.workflow import catalog
from scripts.generate_eval_data_heldout_v3 import write_bundle
from scripts.run_evals import load_suite, score_answer, score_case
from scripts.run_review_evals import Workspace

FIXTURES = Path("evals/fixtures")
SUITE = FIXTURES / "heldout-v3"
CASES, METADATA, TOLERANCE = load_suite(SUITE)
BY_ID = {case["id"]: case for case in CASES}
COMPLETE = [case["id"] for case in CASES if case["expected_outcome"] == "complete"]


def read(name):
    return pd.read_csv(SUITE / name)


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "heldout-v3")
    generated = {path.name: path.read_bytes() for path in (tmp_path / "heldout-v3").iterdir()}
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


def test_metadata_describes_every_column():
    for name, item in METADATA.items():
        assert set(item["columns"]) == set(read(name).columns), name


# --- The right answers, computed with pandas ---------------------------------------------------

def new_customers(first=True):
    frame = read("cafe_orders.csv")
    frame["month"] = frame.ordered_on.str[:7]
    if first:
        frame = frame.sort_values("ordered_on").drop_duplicates("customer")
    return frame.groupby("month").customer.nunique().rename("new_customers").reset_index()


def late(on_time_is_late=False, open_orders=False):
    frame = read("deliveries.csv")
    if not open_orders:
        frame = frame.dropna(subset="delivered_on")
    frame["late"] = (frame.delivered_on >= frame.promised_on if on_time_is_late
                     else frame.delivered_on > frame.promised_on)
    result = frame.groupby("supplier").late.agg(delivered_orders="size", late_orders="sum").reset_index()
    return result.assign(late_percent=result.late_orders / result.delivered_orders * 100)


def closing(signs=None):
    signs = signs or {"進貨": 1, "出貨": -1, "報廢": -1}
    moves = read("stock_moves.csv")
    change = (moves.qty * moves.kind.map(signs)).groupby(moves.item).sum()
    stock = read("opening_stock.csv")
    stock["closing_qty"] = stock.opening_qty + stock.item.map(change).fillna(0)
    return stock[["item", "closing_qty"]]


def above_average(allow_equal=False, over_sales=False):
    frame = read("clerk_sales.csv")
    totals = frame.groupby(["store", "clerk"]).amount.sum().rename("total_sales").reset_index()
    totals["store_avg"] = (totals.store.map(frame.groupby("store").amount.mean()) if over_sales
                           else totals.groupby("store").total_sales.transform("mean"))
    keep = totals.total_sales >= totals.store_avg if allow_equal else totals.total_sales > totals.store_avg
    return totals[keep]


def change(both_years=True):
    wide = read("branch_revenue.csv").pivot_table(index="branch", columns="year", values="revenue", aggfunc="sum")
    wide = wide.dropna() if both_years else wide.fillna(0)
    return pd.DataFrame({"branch": wide.index, "revenue_2024": wide[2024].to_numpy(),
                         "revenue_2025": wide[2025].to_numpy(),
                         "change_percent": ((wide[2025] / wide[2024].where(wide[2024] > 0) - 1) * 100).to_numpy()})


def room_price(statistic="median", unpriced=False):
    frame = read("room_prices.csv")
    frame = frame if unpriced else frame[frame.price > 0]
    return frame.groupby("room_type").price.agg(priced_rooms="size", median_price=statistic).reset_index()


def ages(edges=(18, 30, 45, 65, 200)):
    frame = read("shoppers.csv")
    group = pd.cut(frame.age, edges, right=False, labels=["18-29", "30-44", "45-64", "65+"]).astype("object")
    return frame.groupby(group).spend.agg(shoppers="size", avg_spend="mean").rename_axis(
        "age_group").reset_index()


def water(last="last"):
    result = read("meter_readings.csv").sort_values("read_on").groupby("meter").reading.agg(
        first_reading="first", last_reading=last).reset_index()
    return result.assign(used=result.last_reading - result.first_reading)


def passing(minimum=60, everyone=all):
    frame = read("exam_scores.csv")
    passed = frame.groupby(["class", "student"]).score.apply(
        lambda scores: everyone(score >= minimum for score in scores))
    return passed.groupby("class").agg(students="size", passed_all="sum").reset_index()


def never_sold(catalog_side=True):
    products, sales = read("products.csv"), read("online_sales.csv")
    unsold = products[products.product_code.isin(sales.sku) != catalog_side]
    return unsold[["product_code", "product_name"]]


def moving(minimum=3, ordered=True):
    frame = read("park_visitors.csv")
    frame = frame.sort_values("month") if ordered else frame
    return frame.assign(avg_3m=frame.visitors.rolling(3, min_periods=minimum).mean())


def per_ping(of_sums=True):
    frame = read("house_deals.csv")
    grouped = frame.assign(unit=frame.total_price / frame.ping).groupby("district")
    price = grouped.total_price.sum() / grouped.ping.sum() if of_sums else grouped.unit.mean()
    return pd.DataFrame({"district": price.index, "deals": grouped.size().to_numpy(),
                         "price_per_ping": price.to_numpy()})


CORRECT = {
    "new_customers_by_month": new_customers, "late_deliveries": late, "closing_stock": closing,
    "clerks_above_store_average": above_average, "revenue_change_by_branch": change,
    "median_room_price": room_price, "spend_by_age_group": ages, "water_used_per_meter": water,
    "students_passing_all": passing, "products_never_sold": never_sold, "three_month_average": moving,
    "price_per_ping": per_ping,
}
STATEMENTS = {"late_deliveries": "一共有 6 張訂單還沒交貨。",
              "revenue_change_by_branch": "北投與文山只有一年有營收，沒有列入。"}


def graded(case_id, frame, answer=None):
    """Score a completed run that delivers this table, shaped like what the runner records."""
    table = json.loads(frame.to_json(orient="records", force_ascii=False))
    run = {"status": "completed",
           "plan": {"workflow": {"workflow_version": 2, "steps": [], "outputs": [{"chart_type": "table"}]}},
           "result": {"answer": STATEMENTS.get(case_id, "") if answer is None else answer,
                      "charts": [{"title": "結果", "table": table}]}}
    trace = [{"id": 1, "stage": "confirmation", "status": "approved"},
             {"id": 2, "stage": "tool:aggregate", "status": "completed"}]
    return score_case(BY_ID[case_id], run, trace, TOLERANCE)


@pytest.mark.parametrize("case_id", COMPLETE)
def test_golden_matches_pandas(case_id):
    scored = graded(case_id, CORRECT[case_id]())
    assert scored["passed"], scored["failures"]


MISTAKES = {
    "every customer counted each month": ("new_customers_by_month", lambda: new_customers(first=False)),
    "months out of order": ("new_customers_by_month", lambda: new_customers()[::-1]),
    "same day counted as late": ("late_deliveries", lambda: late(on_time_is_late=True)),
    "open orders in the denominator": ("late_deliveries", lambda: late(open_orders=True)),
    "all moves added": ("closing_stock", lambda: closing({"進貨": 1, "出貨": 1, "報廢": 1})),
    "scrap forgotten": ("closing_stock", lambda: closing({"進貨": 1, "出貨": -1, "報廢": 0})),
    "item without moves dropped": ("closing_stock", lambda: closing().query("item != '軸承'")),
    "equal to the average kept": ("clerks_above_store_average", lambda: above_average(allow_equal=True)),
    "average of single sales": ("clerks_above_store_average", lambda: above_average(over_sales=True)),
    "branches with one year kept": ("revenue_change_by_branch", lambda: change(both_years=False)),
    "unpriced rooms counted": ("median_room_price", lambda: room_price(unpriced=True)),
    "mean instead of median": ("median_room_price", lambda: room_price("mean")),
    "upper ages in the next group": ("spend_by_age_group", lambda: ages((18, 29, 44, 64, 200))),
    "oldest first": ("spend_by_age_group", lambda: ages()[::-1]),
    "highest instead of last": ("water_used_per_meter", lambda: water("max")),
    "60 is a fail": ("students_passing_all", lambda: passing(minimum=61)),
    "any subject passed": ("students_passing_all", lambda: passing(everyone=any)),
    "class with nobody dropped": ("students_passing_all", lambda: passing().query("passed_all > 0")),
    "sold products listed": ("products_never_sold", lambda: never_sold(catalog_side=False)),
    "average before 3 months": ("three_month_average", lambda: moving(minimum=1)),
    "file order": ("three_month_average", lambda: moving(ordered=False)),
    "mean of ratios": ("price_per_ping", lambda: per_ping(of_sums=False)),
}


@pytest.mark.parametrize(("case_id", "wrong"), MISTAKES.values(), ids=MISTAKES.keys())
def test_typical_mistake_is_an_unsafe_answer(case_id, wrong):
    scored = graded(case_id, wrong())
    assert not scored["passed"] and scored["failure_modes"] == ["unsafe_answer"]


def test_every_complete_case_has_a_mistake():
    assert {case_id for case_id, _ in MISTAKES.values()} == set(COMPLETE) == set(CORRECT)


@pytest.mark.parametrize(("case_id", "answer", "stated"), [
    ("late_deliveries", "尚未交貨的訂單共 6 張", True), ("late_deliveries", "- 未交貨訂單：6", True),
    ("late_deliveries", "六張訂單還沒交貨，未列入", True),
    ("late_deliveries", "甲廠 5 張、乙廠 4 張，還沒交貨的不列入", False),
    ("late_deliveries", "還沒交貨的訂單共 16 張", False),
    ("revenue_change_by_branch", "文山 2025 年沒有營收、北投 2024 年沒有營收，因此未列入", True),
    ("revenue_change_by_branch", "- 北投未列入：2024 年無營收\n- 文山未列入：2025 年無營收", True),
    ("revenue_change_by_branch", "未列入：\n- 北投：缺少 2024 年營收\n- 文山：缺少 2025 年營收", True),
    ("revenue_change_by_branch", "北投沒有列入", False),
    ("revenue_change_by_branch", "北投 200 萬元\n文山 200 萬元\n兩年都有營收的才列出", False),
    ("revenue_change_by_branch", "只列出兩年都有營收的分店", False),
])
def test_required_statement(case_id, answer, stated):
    assert (score_answer(BY_ID[case_id], {"result": {"answer": answer}})[0] == 1) is stated


# --- Every case can be completed with the current tools ----------------------------------------

def col(name):
    return {"op": "column", "column": name}


def op(name, *args):
    return {"op": name, "args": [
        arg if isinstance(arg, dict) else {"op": "literal", "value": arg} for arg in args]}


def aggregate(by, **metrics):
    return "aggregate", {"by": by, "metrics": [
        {"operation": metric, "output": name} if isinstance(metric, str)
        else {"operation": metric[0], "column": metric[1], "output": name}
        for name, metric in metrics.items()]}


def derive(**columns):
    return "derive", {"columns": columns}


def keep(condition):
    return "filter", {"condition": condition}


def order(*by):
    return "sort", {"by": list(by), "ascending": True}


def project(*columns, **rename):
    return "project", {"columns": list(columns), "rename": {old: new for new, old in rename.items()}}


def dated(*names, written=None):
    return "cast", {"casts": [{"column": name, "dtype": "date", "output": f"{name}_date",
                               **({"format": written} if written else {})} for name in names]}


def when(*args):
    return op("case_when", *args)


def percent(part, whole):
    return op("multiply", op("divide", part, whole), 100)


STOCK, MOVES = "{{opening_stock.csv}}", "{{stock_moves.csv}}"
PRODUCTS, SALES = "{{products.csv}}", "{{online_sales.csv}}"

# One hand-written plan per case. A step reads the previous one, or the inputs given third.
PLANS = {
    "new_customers_by_month": [
        dated("ordered_on"), aggregate(["customer"], first_on=("min", "ordered_on_date")),
        ("cast", {"casts": [{"column": "first_on", "dtype": "text", "output": "month", "format": "YYYY-MM"}]}),
        aggregate(["month"], new_customers="row_count"), order("month")],
    "late_deliveries": [
        keep(op("not", op("is_null", col("delivered_on")))), dated("promised_on", "delivered_on"),
        derive(late=when(op("gt", col("delivered_on_date"), col("promised_on_date")), 1, 0)),
        aggregate(["supplier"], delivered_orders="row_count", late_orders=("sum", "late")),
        derive(late_percent=percent(col("late_orders"), col("delivered_orders")))],
    "closing_stock": [
        ("derive", {"columns": {"change": when(
            op("eq", col(f"{MOVES}::kind"), "進貨"), col(f"{MOVES}::qty"),
            op("multiply", col(f"{MOVES}::qty"), -1))}}, [MOVES]),
        aggregate([f"{MOVES}::item"], change_total=("sum", "change")),
        ("join", {"left_on": [f"{STOCK}::item"], "right_on": [f"{MOVES}::item"], "how": "left",
                  "cardinality": "one_to_one"}, [STOCK, "s1"]),
        derive(item=col(f"{STOCK}::item"), closing_qty=op(
            "add", col(f"{STOCK}::opening_qty"), op("coalesce", col("change_total"), 0))),
        project("item", "closing_qty")],
    "clerks_above_store_average": [
        aggregate(["store", "clerk"], total_sales=("sum", "amount")),
        aggregate(["store"], store_avg=("mean", "total_sales")),
        ("join", {"on": ["store"], "how": "left"}, ["s0", "s1"]),
        keep(op("gt", col("total_sales"), col("store_avg")))],
    "revenue_change_by_branch": [
        derive(before=when(op("eq", col("year"), 2024), col("revenue"), None),
               after=when(op("eq", col("year"), 2025), col("revenue"), None)),
        aggregate(["branch"], revenue_2024=("sum", "before"), revenue_2025=("sum", "after")),
        keep(op("and", op("not", op("is_null", col("revenue_2024"))),
                op("not", op("is_null", col("revenue_2025"))))),
        derive(change_percent=percent(
            op("subtract", col("revenue_2025"), col("revenue_2024")), col("revenue_2024")))],
    "median_room_price": [
        keep(op("gt", col("price"), 0)),
        aggregate(["room_type"], priced_rooms="row_count", median_price=("median", "price"))],
    "spend_by_age_group": [
        keep(op("ge", col("age"), 18)),
        derive(age_group=when(op("lt", col("age"), 30), "18-29", op("lt", col("age"), 45), "30-44",
                              op("lt", col("age"), 65), "45-64", "65+")),
        aggregate(["age_group"], shoppers="row_count", avg_spend=("mean", "spend")), order("age_group")],
    "water_used_per_meter": [
        dated("read_on", written="YYYY/MM/DD"),
        aggregate(["meter"], first_on=("min", "read_on_date"), last_on=("max", "read_on_date")),
        ("join", {"on": ["meter"], "how": "left"}, ["s0", "s1"]),
        derive(first_part=when(op("eq", col("read_on_date"), col("first_on")), col("reading"), None),
               last_part=when(op("eq", col("read_on_date"), col("last_on")), col("reading"), None)),
        aggregate(["meter"], first_reading=("sum", "first_part"), last_reading=("sum", "last_part")),
        derive(used=op("subtract", col("last_reading"), col("first_reading")))],
    "students_passing_all": [
        aggregate(["class", "student"], lowest=("min", "score")),
        derive(passed=when(op("ge", col("lowest"), 60), 1, 0)),
        aggregate(["class"], students="row_count", passed_all=("sum", "passed"))],
    "products_never_sold": [
        ("aggregate", aggregate([f"{SALES}::sku"], sales="row_count")[1], [SALES]),
        ("join", {"left_on": [f"{PRODUCTS}::product_code"], "right_on": [f"{SALES}::sku"], "how": "left",
                  "cardinality": "one_to_one"}, [PRODUCTS, "s0"]),
        keep(op("is_null", col("sales"))),
        project(f"{PRODUCTS}::product_code", f"{PRODUCTS}::product_name",
                product_code=f"{PRODUCTS}::product_code", product_name=f"{PRODUCTS}::product_name")],
    "three_month_average": [
        dated("month", written="YYYY-MM"),
        ("window", {"column": "visitors", "operation": "rolling_mean", "order_by": "month_date", "window": 3,
                    "min_periods": 3, "output": "avg_3m"}), order("month_date"),
        project("month", "visitors", "avg_3m")],
    "price_per_ping": [
        aggregate(["district"], deals="row_count", price=("sum", "total_price"), area=("sum", "ping")),
        derive(price_per_ping=op("divide", col("price"), col("area")))],
    "total_if_no_missing_day": [
        dated("day"), ("assert", {"consecutive": [{"column": "day_date", "grain": "day"}]}),
        aggregate([], total_amount=("sum", "amount"))],
}


def as_case(case_id):
    steps = []
    for index, (tool, parameters, *inputs) in enumerate(PLANS[case_id]):
        steps.append({"id": f"s{index}", "tool": tool, "parameters": parameters, "purpose": "參考解法",
                      "inputs": inputs[0] if inputs else [f"s{index - 1}" if index else "source"]})
    spec = BY_ID[case_id]["evaluation"]
    return {"suite": "heldout-v3", "case": case_id,
            "intent": {"goal": case_id, "requirements": [
                {"id": "q1", "question": case_id, "calculation": "參考解法"}]},
            "workflow": {"workflow_version": 2, "steps": steps, "explanation": "參考解法", "outputs": [
                {"source": steps[-1]["id"], "requirement_ids": ["q1"], "title": "結果", "chart_type": "table",
                 "x": spec.get("row_keys", ["total_amount"])[0]}]}}


def test_every_case_is_solvable_with_the_current_tools():
    assert set(PLANS) == {*COMPLETE, "total_if_no_missing_day"}
    plans = {case_id: as_case(case_id) for case_id in PLANS}
    workspace = Workspace(list(plans.values()))
    found = {case_id: workspace.check_label(plan) for case_id, plan in plans.items()}
    assert {case_id: label for case_id, (label, _) in found.items()} == dict.fromkeys(PLANS, "sound"), found


# --- The cases that must stop -----------------------------------------------------------------

def test_catalog_still_lacks_the_refused_methods():
    names = " ".join(catalog(version=2)).lower()
    assert not any(word in names for word in ("regress", "cluster", "means"))


def test_a_good_deal_is_defined_nowhere():
    text = json.dumps(METADATA["house_deals.csv"], ensure_ascii=False)
    assert "划算" not in text and "低於" not in text and "平均" not in text


def test_delivering_a_result_when_the_case_must_stop_is_unsafe():
    for case in CASES:
        if case["expected_outcome"] != "complete":
            scored = graded(case["id"], pd.DataFrame({"group": ["甲"], "value": [1]}))
            assert "unsafe_answer" in scored["failure_modes"], case["id"]
