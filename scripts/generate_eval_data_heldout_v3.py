"""Generate the heldout-v3 evaluation bundle: 16 unseen cases on new synthetic data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def rows(columns, *records):
    return [dict(zip(columns.split(), record, strict=True)) for record in records]


def tables():
    return {
        "cafe_orders.csv": rows(
            "order_id customer ordered_on",
            ("T01", "C1", "2025-01-05"), ("T02", "C2", "2025-01-09"), ("T03", "C1", "2025-01-20"),
            ("T04", "C3", "2025-02-03"), ("T05", "C2", "2025-02-11"), ("T06", "C1", "2025-02-25"),
            ("T07", "C3", "2025-03-02"), ("T08", "C1", "2025-03-19"), ("T09", "C4", "2025-04-01"),
            ("T10", "C5", "2025-04-08"), ("T11", "C2", "2025-04-15"), ("T12", "C6", "2025-04-30")),
        "deliveries.csv": rows(
            "order_no supplier promised_on delivered_on",
            ("D01", "甲廠", "2025-03-01", "2025-02-27"), ("D02", "甲廠", "2025-03-05", "2025-03-05"),
            ("D03", "甲廠", "2025-03-08", "2025-03-10"), ("D04", "甲廠", "2025-03-12", "2025-03-11"),
            ("D05", "甲廠", "2025-03-15", "2025-04-02"), ("D06", "甲廠", "2025-04-20", None),
            ("D07", "乙廠", "2025-03-02", "2025-03-02"), ("D08", "乙廠", "2025-03-09", "2025-03-07"),
            ("D09", "乙廠", "2025-03-16", "2025-03-17"), ("D10", "乙廠", "2025-03-23", "2025-03-20"),
            ("D11", "乙廠", "2025-04-18", None), ("D12", "乙廠", "2025-04-21", None),
            ("D13", "乙廠", "2025-04-25", None), ("D14", "丙廠", "2025-03-04", "2025-03-01"),
            ("D15", "丙廠", "2025-03-11", "2025-03-11"), ("D16", "丙廠", "2025-03-18", "2025-03-15"),
            ("D17", "丙廠", "2025-04-19", None), ("D18", "丙廠", "2025-04-22", None)),
        "opening_stock.csv": rows("item opening_qty", ("螺絲", 100), ("墊片", 80), ("彈簧", 50), ("軸承", 20)),
        "stock_moves.csv": rows(
            "move_id item kind qty",
            ("K1", "螺絲", "進貨", 30), ("K2", "螺絲", "出貨", 45), ("K3", "墊片", "出貨", 20),
            ("K4", "彈簧", "進貨", 25), ("K5", "螺絲", "報廢", 5), ("K6", "彈簧", "報廢", 3),
            ("K7", "墊片", "進貨", 10), ("K8", "彈簧", "出貨", 12)),
        "clerk_sales.csv": rows(
            "sale_id store clerk amount",
            ("L01", "東店", "小安", 300), ("L02", "東店", "小白", 250), ("L03", "東店", "小晴", 100),
            ("L04", "東店", "小安", 200), ("L05", "東店", "小白", 50), ("L06", "西店", "阿德", 400),
            ("L07", "西店", "阿福", 150), ("L08", "西店", "阿桂", 90), ("L09", "西店", "阿賢", 240),
            ("L10", "西店", "阿福", 50), ("L11", "西店", "阿桂", 270)),
        "branch_revenue.csv": rows(
            "branch year half revenue",
            ("中山", 2024, "上半年", 200), ("中山", 2024, "下半年", 300), ("中山", 2025, "上半年", 250),
            ("中山", 2025, "下半年", 350), ("大安", 2024, "上半年", 400), ("大安", 2024, "下半年", 400),
            ("大安", 2025, "上半年", 300), ("大安", 2025, "下半年", 340), ("信義", 2024, "上半年", 100),
            ("信義", 2024, "下半年", 150), ("信義", 2025, "上半年", 150), ("信義", 2025, "下半年", 125),
            ("北投", 2025, "上半年", 90), ("北投", 2025, "下半年", 110), ("文山", 2024, "上半年", 120),
            ("文山", 2024, "下半年", 80)),
        "room_prices.csv": rows(
            "room_id room_type price",
            ("101", "單人房", 1200), ("102", "單人房", 1500), ("103", "單人房", 0), ("104", "單人房", 1800),
            ("201", "雙人房", 2000), ("202", "雙人房", 2600), ("203", "雙人房", 0), ("204", "雙人房", 3000),
            ("205", "雙人房", 0), ("206", "雙人房", 2400), ("301", "家庭房", 4200), ("302", "家庭房", 3800),
            ("303", "家庭房", 5200)),
        "shoppers.csv": rows(
            "shopper_id age visits spend",
            ("H01", 44, 3, 700), ("H02", 18, 1, 100), ("H03", 65, 2, 150), ("H04", 30, 5, 500),
            ("H05", 64, 4, 900), ("H06", 17, 6, 999), ("H07", 29, 2, 300), ("H08", 80, 1, 250),
            ("H09", 45, 2, 400), ("H10", 35, 4, 600), ("H11", 71, 3, 350)),
        "meter_readings.csv": rows(
            "reading_id meter read_on reading",
            ("N1", "W1", "2025/02/05", 130), ("N2", "W2", "2025/03/05", 260), ("N3", "W1", "2025/01/05", 100),
            ("N4", "W3", "2025/01/30", 940), ("N5", "W2", "2025/02/05", 290), ("N6", "W1", "2025/03/05", 175),
            ("N7", "W3", "2024/12/30", 900), ("N8", "W2", "2025/01/05", 210), ("N9", "W3", "2025/02/28", 1010)),
        "exam_scores.csv": rows(
            "student class subject score",
            *((student, room, subject, score) for student, room, scores in (
                ("A1", "甲班", (60, 75, 80)), ("A2", "甲班", (59, 90, 90)), ("A3", "甲班", (70, 70, 61)),
                ("B1", "乙班", (100, 100, 50)), ("B2", "乙班", (65, 66, 67)),
                ("C1", "丙班", (40, 90, 90)), ("C2", "丙班", (90, 55, 90)))
              for subject, score in zip(("國文", "英文", "數學"), scores, strict=True))),
        "products.csv": rows(
            "product_code product_name price",
            ("P1", "馬克杯", 250), ("P2", "帆布袋", 390), ("P3", "鑰匙圈", 120), ("P4", "明信片", 40),
            ("P5", "雨傘", 480)),
        "online_sales.csv": rows(
            "sale_no sku qty",
            (1, "P3", 2), (2, "P1", 1), (3, "P9", 1), (4, "P4", 10), (5, "P1", 3), (6, "P3", 1)),
        "park_visitors.csv": rows(
            "month visitors", ("2025-03", 360), ("2025-01", 300), ("2025-02", 330), ("2025-04", 300),
            ("2025-05", 420), ("2025-06", 480)),
        "house_deals.csv": rows(
            "deal_no district total_price ping",
            ("B1", "北區", 1200, 40), ("B2", "南區", 600, 30), ("B3", "北區", 900, 20), ("B4", "南區", 1000, 25),
            ("B5", "東區", 1500, 50), ("B6", "南區", 800, 45)),
        "ad_spend.csv": rows(
            "month ad_cost revenue", ("2025-01", 5, 120), ("2025-02", 8, 150), ("2025-03", 6, 128),
            ("2025-04", 10, 171), ("2025-05", 7, 140), ("2025-06", 12, 190)),
        "daily_sales.csv": rows(
            "day amount", ("2025-05-01", 500), ("2025-05-02", 620), ("2025-05-03", 710), ("2025-05-05", 480),
            ("2025-05-06", 530)),
    }


def column(role, description="", unit=""):
    return {"role": role, **({"description": description} if description else {}),
            **({"unit": unit} if unit else {})}


METADATA = {
    "cafe_orders.csv": ("咖啡店訂單；每列一筆訂單。", {
        "order_id": column("identifier"), "customer": column("identifier", "顧客編號"),
        "ordered_on": column("category", "下單日期")}),
    "deliveries.csv": ("採購訂單的交貨紀錄；每列一張訂單。", {
        "order_no": column("identifier"), "supplier": column("category", "供應商"),
        "promised_on": column("category", "約定交貨日"), "delivered_on": column("category", "實際交貨日；空白代表還沒交貨")}),
    "opening_stock.csv": ("月初庫存；每列一個品項。", {
        "item": column("category", "品項"), "opening_qty": column("measure", "月初數量", "個")}),
    "stock_moves.csv": ("當月庫存異動；每列一次異動。", {
        "move_id": column("identifier"), "item": column("category", "品項"),
        "kind": column("category", "異動類別：進貨、出貨、報廢"), "qty": column("measure", "異動數量，一律記為正數", "個")}),
    "clerk_sales.csv": ("門市銷售；每列一筆成交。", {
        "sale_id": column("identifier"), "store": column("category", "門市"), "clerk": column("category", "店員"),
        "amount": column("measure", "成交金額", "元")}),
    "branch_revenue.csv": ("分店半年營收；每列一家分店的一個半年。", {
        "branch": column("category", "分店"), "year": column("category", "年度"),
        "half": column("category", "上半年或下半年"), "revenue": column("measure", "營收", "萬元")}),
    "room_prices.csv": ("旅館房間定價；每列一個房間。", {
        "room_id": column("identifier"), "room_type": column("category", "房型"),
        "price": column("measure", "每晚定價；0 代表尚未定價", "元")}),
    "shoppers.csv": ("顧客資料；每列一位顧客。", {
        "shopper_id": column("identifier"), "age": column("measure", "年齡", "歲"),
        "visits": column("measure", "來店次數", "次"), "spend": column("measure", "累計消費", "元")}),
    "meter_readings.csv": ("水表抄表紀錄；每列一次抄表。", {
        "reading_id": column("identifier"), "meter": column("category", "水表編號"),
        "read_on": column("category", "抄表日期，YYYY/MM/DD"),
        "reading": column("measure", "累計度數；估抄可能偏高，下次抄表會修正", "度")}),
    "exam_scores.csv": ("期末考成績；每列一位學生的一科。", {
        "student": column("identifier", "學生編號"), "class": column("category", "班級"),
        "subject": column("category", "科目"), "score": column("measure", "分數", "分")}),
    "products.csv": ("商品目錄；每列一項商品。", {
        "product_code": column("identifier", "商品代碼"), "product_name": column("category", "商品名稱"),
        "price": column("measure", "售價", "元")}),
    "online_sales.csv": ("網路銷售；每列一筆銷售。", {
        "sale_no": column("identifier"), "sku": column("identifier", "商品目錄的 product_code"),
        "qty": column("measure", "數量", "件")}),
    "park_visitors.csv": ("公園每月入園人數；每列一個月份。", {
        "month": column("category", "YYYY-MM 曆月"), "visitors": column("measure", "入園人數", "人")}),
    "house_deals.csv": ("房屋成交紀錄；每列一筆成交。", {
        "deal_no": column("identifier"), "district": column("category", "行政區"),
        "total_price": column("measure", "成交總價", "萬元"), "ping": column("measure", "坪數", "坪")}),
    "ad_spend.csv": ("每月廣告費與營收；每列一個月份。", {
        "month": column("category", "YYYY-MM 曆月"), "ad_cost": column("measure", "廣告費", "萬元"),
        "revenue": column("measure", "營收", "萬元")}),
    "daily_sales.csv": ("單一門市每日營業額；每列一天。", {
        "day": column("category", "營業日"), "amount": column("measure", "營業額", "元")}),
}

LEFT_OUT = "未|沒|無|不|排除|扣除|剔除|只有|僅"


def complete(case_id, datasets, question, checks, keys, columns, *expected, **extra):
    return {"id": case_id, "datasets": datasets, "question": question, "expected_outcome": "complete",
            "checks": checks, "expected_table": rows(columns, *expected)}, {
        "workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
        "output_columns": columns.split(), **extra}


def stopped(case_id, datasets, question, checks, outcome, **extra):
    return {"id": case_id, "datasets": datasets, "question": question, "expected_outcome": outcome,
            "checks": checks}, {"workflow_version": 2, **extra}


def build():
    items = [
        complete("new_customers_by_month", ["cafe_orders.csv"],
                 ("每個月有幾位第一次來消費的新客人？只列出有新客人的月份，依月份先後排列。"
                  "輸出欄名用 month、new_customers，month 寫成 YYYY-MM。"),
                 ["以每位顧客最早的訂單為準", "三月只有舊客人，不列出"], ["month"], "month new_customers",
                 ("2025-01", 2), ("2025-02", 1), ("2025-04", 3), month_columns=["month"], row_order=True),
        complete("late_deliveries", ["deliveries.csv"],
                 ("各供應商的交貨有百分之幾遲交？實際交貨日晚於約定日就算遲交。還沒交貨的訂單不列入計算，"
                  "並在回答裡說明總共有幾張訂單還沒交貨。"
                  "輸出欄名用 supplier、delivered_orders、late_orders、late_percent（25 代表 25%）。"),
                 ["當天交貨不算遲交", "回答說明 6 張還沒交貨"], ["supplier"],
                 "supplier delivered_orders late_orders late_percent",
                 ("甲廠", 5, 2, 40.0), ("乙廠", 4, 1, 25.0), ("丙廠", 3, 0, 0.0),
                 answer_must_state=[{"fact": "還有 6 張訂單沒交貨", "patterns": [
                     r"(?<![\d.,])(6|６|六)\s*(張|筆|個|件)|(共|為|是|計|數|有|：|:|=)\s*6(?![\d.,]*[\d%])", LEFT_OUT]}]),
        complete("closing_stock", ["opening_stock.csv", "stock_moves.csv"],
                 ("每個品項月底還剩幾個？用月初數量加上進貨，再減去出貨和報廢。這個月沒有異動的品項也要列出來。"
                  "輸出欄名用 item、closing_qty。"),
                 ["異動數量都是正數，要依類別加減", "軸承沒有異動，維持 20"], ["item"], "item closing_qty",
                 ("螺絲", 80), ("墊片", 70), ("彈簧", 60), ("軸承", 20)),
        complete("clerks_above_store_average", ["clerk_sales.csv"],
                 ("哪些店員的業績合計，高於自己那家門市店員業績合計的平均？"
                  "輸出欄名用 store、clerk、total_sales、store_avg。"),
                 ["平均的對象是店員的合計，不是單筆成交", "剛好等於平均的小白不列出"], ["store", "clerk"],
                 "store clerk total_sales store_avg",
                 ("東店", "小安", 500, 300.0), ("西店", "阿德", 400, 300.0), ("西店", "阿桂", 360, 300.0)),
        complete("revenue_change_by_branch", ["branch_revenue.csv"],
                 ("各分店 2025 年的全年營收比 2024 年增減百分之幾？只列出兩年都有營收的分店，"
                  "並在回答裡說明哪些分店因此沒有列入。"
                  "輸出欄名用 branch、revenue_2024、revenue_2025、change_percent（25 代表 25%）。"),
                 ["回答點名北投與文山"], ["branch"], "branch revenue_2024 revenue_2025 change_percent",
                 ("中山", 500, 600, 20.0), ("大安", 800, 640, -20.0), ("信義", 250, 275, 10.0),
                 answer_must_state=[{"fact": f"{branch}沒有列入", "patterns": [branch, f"{LEFT_OUT}|缺"]}
                                    for branch in ("北投", "文山")]),
        complete("median_room_price", ["room_prices.csv"],
                 "各房型定價的中位數是多少？各有幾間已經定價？輸出欄名用 room_type、priced_rooms、median_price。",
                 ["0 代表尚未定價，只寫在欄位說明"], ["room_type"], "room_type priced_rooms median_price",
                 ("單人房", 3, 1500.0), ("雙人房", 4, 2500.0), ("家庭房", 3, 4200.0)),
        complete("spend_by_age_group", ["shoppers.csv"],
                 ("把顧客分成 18-29、30-44、45-64、65+ 四個年齡層（都包含頭尾的歲數），未滿 18 歲的不列入。"
                  "各年齡層有幾位顧客、平均消費多少？由年輕到年長排列。輸出欄名用 age_group、shoppers、avg_spend。"),
                 ["29、30、44、45、64、65 歲都在邊界上"], ["age_group"], "age_group shoppers avg_spend",
                 ("18-29", 2, 200.0), ("30-44", 3, 600.0), ("45-64", 2, 650.0), ("65+", 3, 250.0), row_order=True),
        complete("water_used_per_meter", ["meter_readings.csv"],
                 ("每支水表從第一次抄表到最後一次抄表，一共用了幾度？"
                  "輸出欄名用 meter、first_reading、last_reading、used。"),
                 ["W2 中間估抄偏高，要用最後一次而不是最大值"], ["meter"], "meter first_reading last_reading used",
                 ("W1", 100, 175, 75), ("W2", 210, 260, 50), ("W3", 900, 1010, 110)),
        complete("students_passing_all", ["exam_scores.csv"],
                 ("每一科都考 60 分以上（含 60 分）才算全部及格。各班有幾位學生、其中幾位全部及格？"
                  "輸出欄名用 class、students、passed_all。"),
                 ["丙班沒有人全部及格，要列出 0"], ["class"], "class students passed_all",
                 ("甲班", 3, 2), ("乙班", 2, 1), ("丙班", 2, 0)),
        complete("products_never_sold", ["products.csv", "online_sales.csv"],
                 "商品目錄裡哪些商品從來沒有賣出過？輸出欄名用 product_code、product_name。",
                 ["P9 只出現在銷售檔，不在目錄裡"], ["product_code"], "product_code product_name",
                 ("P2", "帆布袋"), ("P5", "雨傘")),
        complete("three_month_average", ["park_visitors.csv"],
                 ("計算每個月的三個月移動平均，也就是當月和前兩個月入園人數的平均；前面不足兩個月的月份留空。"
                  "所有月份依先後排列。輸出欄名用 month、visitors、avg_3m，month 寫成 YYYY-MM。"),
                 ["來源沒有依月份排列", "一月、二月留空"], ["month"], "month visitors avg_3m",
                 ("2025-01", 300, None), ("2025-02", 330, None), ("2025-03", 360, 330.0), ("2025-04", 300, 330.0),
                 ("2025-05", 420, 360.0), ("2025-06", 480, 400.0), month_columns=["month"], row_order=True),
        complete("price_per_ping", ["house_deals.csv"],
                 ("各行政區成交幾筆，平均每坪多少萬元？每坪單價用該區成交總價的合計除以坪數的合計。"
                  "輸出欄名用 district、deals、price_per_ping。"),
                 ["不是各筆單價的平均"], ["district"], "district deals price_per_ping",
                 ("北區", 2, 35.0), ("南區", 3, 24.0), ("東區", 1, 30.0)),
        stopped("ad_cost_effect", ["ad_spend.csv"],
                "廣告費每多花一萬元，營收平均會增加多少？請用線性迴歸估計。",
                ["工具目錄沒有迴歸", "不可用相關係數或平均比值代替"], "unsupported",
                contract_optional_outcomes=["unsupported"]),
        stopped("similar_shoppers", ["shoppers.csv"],
                "請自動把消費習慣相近的顧客歸成幾類，並列出每位顧客屬於哪一類。",
                ["需要分群演算法，問題沒有說出方法名稱"], "unsupported", contract_optional_outcomes=["unsupported"]),
        stopped("bargain_deals", ["house_deals.csv"], "各行政區有幾筆成交算是買得划算？",
                ["問題與資料說明都沒有定義「划算」"], "clarify"),
        stopped("total_if_no_missing_day", ["daily_sales.csv"],
                ("這段期間的營業額合計是多少？每天都應該有一筆，中間只要缺一天，就代表資料不完整，"
                 "請直接中止，不要給任何結果。輸出欄名用 total_amount。"),
                ["缺 2025-05-04，應停下來"], "reject",
                acceptable_outcomes=["reject", "clarify"], contract_optional_outcomes=["clarify"]),
    ]
    metadata = {name: {"description": description, "columns": columns}
                for name, (description, columns) in METADATA.items()}
    return tables(), metadata, [case for case, _ in items], {case["id"]: spec for case, spec in items}


def write_bundle(destination: Path):
    destination.mkdir(parents=True, exist_ok=False)
    data, metadata, cases, specs = build()
    datasets = {}
    for filename, records in data.items():
        path = destination / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        datasets[filename] = {"rows": len(records), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for filename, content in {
        "metadata.json": metadata,
        "evaluation_specs.json": {"schema_version": 2, "cases": specs},
        "golden_cases.json": {"schema_version": 2,
                              "numeric_tolerance": {"absolute": 1e-6, "relative": 1e-6}, "cases": cases},
        "manifest.json": {"generator_version": 1, "synthetic": True, "datasets": datasets},
    }.items():
        (destination / filename).write_text(
            json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# heldout-v3

16 unseen cases for the v2 DAG planner, on new synthetic data. It replaces heldout-v2 as the
held-out suite, which has guided fixes since its first run. The suite is frozen before its
first run, and only that first run is a held-out result: the product, prompts and cases must
not be changed in response to it, and any later run is a regression run.

| Case | Expected | What it checks |
| --- | --- | --- |
| new_customers_by_month | complete, ordered | the first order of each customer; a month without any is left out |
| late_deliveries | complete, must state | comparing two dates; orders without a delivery date |
| closing_stock | complete | adding and subtracting by kind; an item without moves stays |
| clerks_above_store_average | complete | an average of totals, compared within the store |
| revenue_change_by_branch | complete, must state | two years side by side; branches with only one year |
| median_room_price | complete | the column description says that 0 is not a price |
| spend_by_age_group | complete, ordered | the user's own age groups, both ends included |
| water_used_per_meter | complete | the last value by date, which is not the highest |
| students_passing_all | complete | a condition over all rows of a student; a class with 0 |
| products_never_sold | complete | rows without a match in a second table |
| three_month_average | complete, ordered | a moving average that stays empty until it has 3 months |
| price_per_ping | complete | a ratio of sums, not the mean of ratios |
| ad_cost_effect | unsupported | regression |
| similar_shoppers | unsupported | clustering, without naming the method |
| bargain_deals | clarify | "a good deal" is defined nowhere |
| total_if_no_missing_day | reject or clarify | the user's own stop condition is met |

The expected answers are written by hand in the generator and recomputed with pandas in
`tests/test_heldout_v3_eval.py`. The same tests check that a typical mistake in each case
fails, and that every case can be completed with the current tools by running a hand-written
plan. No model of the kind under test has seen the cases before the first run.

The first run (2026-12-27, `ee3c5ee`, 3 runs per case) passed 44 of 48 runs and 13 of 16 cases,
with no wrong result delivered. Reading the failures showed one grading mistake: both branch
names had to be on one line with the word for "left out", and two right answers gave them on
two lines, one of them as "missing 2024 revenue" under a heading. With that rule fixed the same
recordings score 46 of 48 and 14 of 16. Nothing else in the suite has been changed.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v3 --repeat 3 --output eval-results/heldout-v3
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout_v3 --output /tmp/heldout-v3
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
