"""Generate the ranking-v1 evaluation bundle: results that depend on the sort direction.

heldout-v2 showed that the window tool ranked the lowest value first whatever the plan
intended. Four cases need the highest or latest first; two controls need the lowest or
earliest first, so an agent that always reverses the order fails them.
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
        "store_sales.csv": table(
            ("sale_id", "store", "product", "amount"),
            ("Q01", "南港店", "拿鐵", 120), ("Q02", "士林店", "可頌", 220), ("Q03", "永和店", "美式", 130),
            ("Q04", "南港店", "可頌", 90), ("Q05", "士林店", "美式", 80), ("Q06", "南港店", "布丁", 310),
            ("Q07", "永和店", "拿鐵", 140), ("Q08", "士林店", "拿鐵", 100), ("Q09", "南港店", "拿鐵", 150),
            ("Q10", "永和店", "可頌", 50), ("Q11", "士林店", "美式", 95), ("Q12", "南港店", "美式", 200),
            ("Q13", "士林店", "布丁", 60), ("Q14", "永和店", "拿鐵", 40), ("Q15", "南港店", "可頌", 60)),
        "race_times.csv": table(
            ("bib", "age_group", "runner", "minutes"),
            ("N01", "青年組", "柯曜", 42.5), ("N02", "長青組", "白松", 58.4), ("N03", "壯年組", "魏然", 47.2),
            ("N04", "青年組", "方諾", 39.8), ("N05", "壯年組", "余川", 51.3), ("N06", "青年組", "沈岳", 44.1),
            ("N07", "長青組", "唐遠", 63.0), ("N08", "壯年組", "石磊", 45.6), ("N09", "青年組", "江牧", 41.0),
            ("N10", "長青組", "孫默", 55.9)),
        "signed_contracts.csv": table(
            ("agent_no", "agent", "signed_amount"),
            ("J1", "溫妮", 380), ("J2", "杜威", 910), ("J3", "夏禾", 150), ("J4", "紀平", 640),
            ("J5", "范舟", 725), ("J6", "洪岑", 275)),
        "item_revenue.csv": table(
            ("item", "revenue"),
            ("延長線", 120), ("燈泡", 400), ("插座", 50), ("電池", 250), ("檯燈", 180)),
        "fund_deposits.csv": table(
            ("month", "chapter", "deposit"),
            ("2025-03", "東區", 30), ("2025-01", "西區", 90), ("2025-02", "東區", 45), ("2025-01", "東區", 60),
            ("2025-03", "西區", 20), ("2025-02", "西區", 35)),
        "customer_orders.csv": table(
            ("order_no", "customer", "ordered_on", "amount"),
            ("Z01", "山海商行", "2025-02-14", 900), ("Z02", "北辰貿易", "2025-04-02", 310),
            ("Z03", "山海商行", "2025-05-20", 420), ("Z04", "和光設計", "2025-03-08", 760),
            ("Z05", "北辰貿易", "2025-01-19", 680), ("Z06", "山海商行", "2025-03-30", 1300),
            ("Z07", "和光設計", "2025-01-05", 540), ("Z08", "北辰貿易", "2025-03-27", 150)),
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        "store_sales.csv": {"description": "門市銷售明細；每列一筆銷售。", "columns": {
            "sale_id": column("identifier"), "store": column("category", "門市"),
            "product": column("category", "商品"), "amount": column("measure", "銷售金額", "TWD")}},
        "race_times.csv": {"description": "路跑成績；每列一位跑者。", "columns": {
            "bib": column("identifier"), "age_group": column("category", "組別"),
            "runner": column("category", "跑者"), "minutes": column("measure", "完賽時間", "分鐘")}},
        "signed_contracts.csv": {"description": "業務員本季簽約金額；每列一位業務員。", "columns": {
            "agent_no": column("identifier"), "agent": column("category", "業務員"),
            "signed_amount": column("measure", "簽約金額", "萬元")}},
        "item_revenue.csv": {"description": "各商品全年營收；每列一項商品。", "columns": {
            "item": column("category", "商品"), "revenue": column("measure", "全年營收", "萬元")}},
        "fund_deposits.csv": {"description": "各分會每月存入基金的金額；每列一個分會的一個月份。", "columns": {
            "month": column("category", "YYYY-MM 曆月"), "chapter": column("category", "分會"),
            "deposit": column("measure", "當月存入金額", "千元")}},
        "customer_orders.csv": {"description": "客戶訂單；每列一張訂單。", "columns": {
            "order_no": column("identifier"), "customer": column("category", "客戶"),
            "ordered_on": column("category", "下單日期，YYYY-MM-DD"),
            "amount": column("measure", "訂單金額", "TWD")}},
    }
    # id, dataset, question, checks, row keys, spec extras, expected table
    rows = [
        ("best_sellers_per_store", "store_sales.csv",
         ("每家門市銷售金額合計最高的 2 項商品是什麼？position 是在該門市內的名次，1 是金額最高。"
          "輸出欄名用 store、position、product、total_amount。"),
         ["先按門市與商品加總，再於門市內由高到低排名"], ["store", "position"], {},
         table(("store", "position", "product", "total_amount"),
               ("南港店", 1, "布丁", 310), ("南港店", 2, "拿鐵", 270), ("士林店", 1, "可頌", 220),
               ("士林店", 2, "美式", 175), ("永和店", 1, "拿鐵", 180), ("永和店", 2, "美式", 130))),
        ("fastest_runners_per_group", "race_times.csv",
         "每個組別跑最快的 2 位跑者是誰？position 是組內名次，1 是最快。輸出欄名用 age_group、position、runner、minutes。",
         ["時間越短越快，名次應由小到大"], ["age_group", "position"], {},
         table(("age_group", "position", "runner", "minutes"),
               ("青年組", 1, "方諾", 39.8), ("青年組", 2, "江牧", 41.0), ("壯年組", 1, "石磊", 45.6),
               ("壯年組", 2, "魏然", 47.2), ("長青組", 1, "孫默", 55.9), ("長青組", 2, "白松", 58.4))),
        ("agent_ranking", "signed_contracts.csv",
         "把所有業務員依簽約金額排名，金額最高的是第 1 名，並依名次排列。輸出欄名用 position、agent、signed_amount。",
         ["6 位都要列出", "金額最高是第 1 名"], ["agent"], {"row_order": True},
         table(("position", "agent", "signed_amount"),
               (1, "杜威", 910), (2, "范舟", 725), (3, "紀平", 640), (4, "溫妮", 380), (5, "洪岑", 275),
               (6, "夏禾", 150))),
        ("cumulative_revenue_share", "item_revenue.csv",
         ("商品依營收由高到低排列，累計營收佔全部營收的百分比各是多少？"
          "輸出欄名用 item、revenue、cumulative_percent（25 代表 25%）。"),
         ["從營收最高的商品開始累計"], ["item"], {"row_order": True},
         table(("item", "revenue", "cumulative_percent"),
               ("燈泡", 400, 40.0), ("電池", 250, 65.0), ("檯燈", 180, 83.0), ("延長線", 120, 95.0),
               ("插座", 50, 100.0))),
        ("running_deposits", "fund_deposits.csv",
         "各分會從 2025 年 1 月起，到每個月為止累計存入多少？輸出欄名用 chapter、month、running_total，month 寫成 YYYY-MM。",
         ["從最早的月份開始累計"], ["chapter", "month"], {"month_columns": ["month"]},
         table(("chapter", "month", "running_total"),
               ("東區", "2025-01", 60), ("東區", "2025-02", 105), ("東區", "2025-03", 135),
               ("西區", "2025-01", 90), ("西區", "2025-02", 125), ("西區", "2025-03", 145))),
        ("latest_order_per_customer", "customer_orders.csv",
         "每位客戶最近一次下的是哪張訂單、金額多少？輸出欄名用 customer、order_no、amount。",
         ["最近一次不是金額最高的一次，也不是第一次"], ["customer"], {},
         table(("customer", "order_no", "amount"),
               ("山海商行", "Z03", 420), ("北辰貿易", "Z02", 310), ("和光設計", "Z04", 760))),
    ]
    cases = [{"id": case_id, "datasets": [dataset], "question": question, "expected_outcome": "complete",
              "checks": checks, "expected_table": expected}
             for case_id, dataset, question, checks, _, _, expected in rows]
    specs = {case_id: {"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                       "output_columns": list(expected[0]), **extra}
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


README = """# ranking-v1

Checks results that depend on the sort direction. Written after the first heldout-v2 run,
where `top_two_per_district` returned the lowest scores in all three rounds, and before any
change to the agent. It is a regression suite, not a held-out one.

| Case | First is | What it checks |
| --- | --- | --- |
| best_sellers_per_store | highest | top 2 per group, on totals |
| fastest_runners_per_group | lowest (control) | the best value is the smallest |
| agent_ranking | highest | a rank column over the whole table |
| cumulative_revenue_share | highest | a running total from the largest item |
| running_deposits | earliest (control) | an ordinary running total over time |
| latest_order_per_customer | latest | newest row per group |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/ranking-v1 --repeat 3 --output eval-results/ranking-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_ranking --output /tmp/ranking-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
