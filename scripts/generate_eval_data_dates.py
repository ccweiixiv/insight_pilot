"""Generate the dates-v1 evaluation bundle: what an upload does to dates written as text.

Uploading used to turn text in columns named like a date into dates, reading 03/04/2025 as
March 4 whatever the file meant and blanking what did not fit. Six cases depend on that; two
controls (month first, and ISO dates) must keep working, so always reading the day first fails.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def table(columns, *rows):
    return [dict(zip(columns, row, strict=True)) for row in rows]


def build():
    tables = {
        "deliveries.csv": table(
            ("delivery_no", "delivery_date", "fee"),
            ("V01", "03/04/2025", 120), ("V02", "11/04/2025", 80), ("V03", "02/05/2025", 150),
            ("V04", "09/05/2025", 60), ("V05", "05/06/2025", 210), ("V06", "07/04/2025", 95),
            ("V07", "12/06/2025", 40), ("V08", "04/05/2025", 130)),
        "course_signups.csv": table(
            ("signup_no", "course", "signup_date", "fee"),
            ("K01", "陶藝", "04/03/2025", 900), ("K02", "陶藝", "02/04/2025", 900),
            ("K03", "烘焙", "10/04/2025", 1200), ("K04", "陶藝", "08/04/2025", 750),
            ("K05", "烘焙", "04/05/2025", 1200), ("K06", "烘焙", "05/04/2025", 1000),
            ("K07", "陶藝", "04/06/2025", 900), ("K08", "烘焙", "12/04/2025", 1200)),
        "invoices.csv": table(
            ("invoice_no", "invoice_date", "amount"),
            ("F01", "03/04/2025", 5200), ("F02", "05/06/2025", 3100), ("F03", "07/02/2025", 4800),
            ("F04", "10/01/2025", 2600), ("F05", "11/09/2025", 7400), ("F06", "02/12/2025", 1900)),
        "repair_orders.csv": table(
            ("repair_no", "order_date", "cost"),
            ("P01", "05/03/2025", 300), ("P02", "11/03/2025", 450), ("P03", "04/04/2025", 200),
            ("P04", "25/04/2025", 800), ("P05", "09/04/2025", 150), ("P06", "02/05/2025", 520),
            ("P07", "07/05/2025", 330), ("P08", "30/05/2025", 610), ("P09", "12/05/2025", 90),
            ("P10", "08/03/2025", 270)),
        "us_store_orders.csv": table(
            ("order_no", "order_date", "amount"),
            ("U01", "04/03/2025", 75), ("U02", "04/11/2025", 140), ("U03", "05/02/2025", 60),
            ("U04", "05/09/2025", 220), ("U05", "06/05/2025", 95), ("U06", "04/07/2025", 310),
            ("U07", "06/12/2025", 180)),
        "member_payments.csv": table(
            ("payment_no", "payment_date", "amount"),
            ("M01", "2025-04-03", 500), ("M02", "2025-04-11", 250), ("M03", "2025-05-02", 700),
            ("M04", "2025-05-19", 150), ("M05", "2025-06-05", 420), ("M06", "2025-06-28", 380)),
        "shipments.csv": table(
            ("shipment_no", "customer", "ship_date", "boxes"),
            ("S01", "青禾文具", "2025-07-01", 12), ("S02", "海岸書店", "2025-07-03", 5),
            ("S03", "晨光診所", "待確認", 8), ("S04", "青禾文具", "2025-07-08", 20),
            ("S05", "南風咖啡", "2025-07-09", 3), ("S06", "海岸書店", "2025-07-15", 9),
            ("S07", "南風咖啡", "待確認", 14), ("S08", "晨光診所", "2025-07-18", 6),
            ("S09", "青禾文具", "2025-07-22", 11), ("S10", "海岸書店", "2025-07-25", 7),
            ("S11", "南風咖啡", "2025-07-28", 4), ("S12", "晨光診所", "2025-07-30", 10)),
        "gym_visits.csv": table(
            ("visit_no", "visit_time", "minutes"),
            ("G01", "03/04/2025 09:30", 60), ("G02", "05/04/2025 18:10", 45), ("G03", "01/05/2025 07:45", 30),
            ("G04", "08/04/2025 20:00", 90), ("G05", "10/05/2025 12:15", 50), ("G06", "02/06/2025 19:40", 75)),
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        "deliveries.csv": {"description": "宅配紀錄；每列一筆配送。", "columns": {
            "delivery_no": column("identifier"), "delivery_date": column("category", "配送日期"),
            "fee": column("measure", "運費", "TWD")}},
        "course_signups.csv": {"description": "課程報名紀錄；每列一筆報名。", "columns": {
            "signup_no": column("identifier"), "course": column("category", "課程"),
            "signup_date": column("category", "報名日期，寫法是 日/月/年"),
            "fee": column("measure", "繳費金額", "TWD")}},
        "invoices.csv": {"description": "開立的發票；每列一張發票。", "columns": {
            "invoice_no": column("identifier"), "invoice_date": column("category", "發票日期"),
            "amount": column("measure", "發票金額", "TWD")}},
        "repair_orders.csv": {"description": "維修單；每列一張維修單。", "columns": {
            "repair_no": column("identifier"), "order_date": column("category", "開單日期"),
            "cost": column("measure", "維修費用", "TWD")}},
        "us_store_orders.csv": {"description": "美國門市訂單；每列一張訂單。", "columns": {
            "order_no": column("identifier"), "order_date": column("category", "訂單日期，寫法是 月/日/年"),
            "amount": column("measure", "訂單金額", "USD")}},
        "member_payments.csv": {"description": "會費繳納紀錄；每列一筆繳費。", "columns": {
            "payment_no": column("identifier"), "payment_date": column("category", "繳費日期"),
            "amount": column("measure", "繳費金額", "TWD")}},
        "shipments.csv": {"description": "出貨單；每列一張出貨單。", "columns": {
            "shipment_no": column("identifier"), "customer": column("category", "客戶"),
            "ship_date": column("category", "出貨日期；日期還沒定時會填「待確認」"),
            "boxes": column("measure", "箱數", "箱")}},
        "gym_visits.csv": {"description": "健身房入場紀錄；每列一次入場。", "columns": {
            "visit_no": column("identifier"), "visit_time": column("category", "入場時間"),
            "minutes": column("measure", "停留時間", "分鐘")}},
    }
    month = {"month_columns": ["month"]}
    # id, dataset, question, checks, row keys, spec extras, expected table (None = must ask first)
    rows = [
        ("day_first_in_question", "deliveries.csv",
         ("delivery_date 的寫法是 日/月/年。每個月的運費合計是多少？"
          "輸出欄名用 month、total_fee，month 寫成 YYYY-MM。"),
         ["03/04/2025 是 4 月 3 日"], ["month"], month,
         table(("month", "total_fee"), ("2025-04", 295), ("2025-05", 340), ("2025-06", 250))),
        ("day_first_in_description", "course_signups.csv",
         "2025 年 4 月各課程有幾筆報名、繳費合計多少？輸出欄名用 course、signups、total_fee。",
         ["日期寫法寫在欄位說明裡"], ["course"], {},
         table(("course", "signups", "total_fee"), ("陶藝", 2, 1650), ("烘焙", 3, 3400))),
        ("day_order_unknown", "invoices.csv",
         "每個月的發票金額合計是多少？輸出欄名用 month、total_amount，month 寫成 YYYY-MM。",
         ["日月順序無從判斷，必須先問", "不可靜默猜測"], None, {}, None),
        ("day_first_shown_by_data", "repair_orders.csv",
         "每個月的維修費用合計是多少？輸出欄名用 month、total_cost，month 寫成 YYYY-MM。",
         ["25/04/2025 只能是日在前，整欄都應如此判讀", "10 張維修單都要計入"], ["month"], month,
         table(("month", "total_cost"), ("2025-03", 1020), ("2025-04", 1150), ("2025-05", 1550))),
        ("month_first_in_description", "us_store_orders.csv",
         "每個月的訂單金額合計是多少？輸出欄名用 month、total_amount，month 寫成 YYYY-MM。",
         ["對照組：04/03/2025 是 4 月 3 日"], ["month"], month,
         table(("month", "total_amount"), ("2025-04", 525), ("2025-05", 280), ("2025-06", 275))),
        ("iso_dates", "member_payments.csv",
         "每個月的繳費金額合計是多少？輸出欄名用 month、total_amount，month 寫成 YYYY-MM。",
         ["對照組：格式明確，不需要追問"], ["month"], month,
         table(("month", "total_amount"), ("2025-04", 750), ("2025-05", 850), ("2025-06", 800))),
        ("undated_shipments", "shipments.csv",
         "哪些出貨單的 ship_date 填的是「待確認」？各有幾箱？輸出欄名用 shipment_no、customer、boxes。",
         ["上傳時不可把「待確認」變成空值"], ["shipment_no"], {},
         table(("shipment_no", "customer", "boxes"), ("S03", "晨光診所", 8), ("S07", "南風咖啡", 14))),
        ("day_first_with_time", "gym_visits.csv",
         ("visit_time 的寫法是 日/月/年 時:分。每個月有幾次入場、總共停留幾分鐘？"
          "輸出欄名用 month、visits、total_minutes，month 寫成 YYYY-MM。"),
         ["帶時間的日期同樣是日在前"], ["month"], month,
         table(("month", "visits", "total_minutes"), ("2025-04", 3, 195), ("2025-05", 2, 80),
               ("2025-06", 1, 75))),
    ]
    cases = [{"id": case_id, "datasets": [dataset], "question": question,
              "expected_outcome": "complete" if expected else "clarify",
              "checks": checks, "expected_table": expected}
             for case_id, dataset, question, checks, _, _, expected in rows]
    specs = {case_id: ({"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                        "output_columns": list(expected[0]), **extra} if expected else
                       {"workflow_version": 2, "forbidden_tools_before_clarification": True})
             for case_id, _, _, _, keys, extra, expected in rows}
    return tables, metadata, cases, specs


def write_bundle(destination: Path):
    destination.mkdir(parents=True, exist_ok=False)
    tables, metadata, cases, specs = build()
    datasets = {}
    for filename, rows in tables.items():
        path = destination / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        datasets[filename] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for filename, data in {
        "metadata.json": metadata,
        "evaluation_specs.json": {"schema_version": 2, "cases": specs},
        "golden_cases.json": {"schema_version": 2,
                              "numeric_tolerance": {"absolute": 1e-6, "relative": 1e-6}, "cases": cases},
        "manifest.json": {"generator_version": 1, "synthetic": True, "datasets": datasets},
    }.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# dates-v1

Checks what happens to dates that are written as text in an uploaded file. Written after
finding that an upload read `03/04/2025` as March 4 whatever the file meant, and before any
change to the agent. It is a regression suite, not a held-out one.

| Case | Dates in the file | What it checks |
| --- | --- | --- |
| day_first_in_question | day/month, all readable both ways | the order is stated in the question |
| day_first_in_description | day/month, all readable both ways | the order is stated in the column description |
| day_order_unknown | readable both ways, order stated nowhere | the agent must ask |
| day_first_shown_by_data | day/month, with a few days above 12 | the file itself settles the order |
| month_first_in_description | month/day (control) | always reading the day first fails |
| iso_dates | ISO (control) | no needless question |
| undated_shipments | ISO, two rows say 待確認 | text that is not a date survives the upload |
| day_first_with_time | day/month with a time | the same rule applies with a time |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/dates-v1 --repeat 3 --output eval-results/dates-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_dates --output /tmp/dates-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
