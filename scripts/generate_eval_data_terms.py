"""Generate the terms-v1 evaluation bundle: business terms with and without a definition.

In the full run at 2f542ea the agent counted every donor as an "important donor" in one round
of three instead of asking. Five cases use a term that nothing defines; three controls define
it in the question, the column description or the codes, so always asking fails them.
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
        "shoppers.csv": table(
            ("shopper_no", "city", "orders_12m", "days_since_last_order"),
            ("H01", "基隆", 14, 95), ("H02", "基隆", 2, 6), ("H03", "基隆", 9, 120), ("H04", "新竹", 3, 4),
            ("H05", "新竹", 1, 11), ("H06", "新竹", 11, 80), ("H07", "嘉義", 5, 33), ("H08", "嘉義", 2, 9),
            ("H09", "嘉義", 16, 14), ("H10", "基隆", 1, 200)),
        "stock_items.csv": table(
            ("item_no", "item", "category", "stock_qty", "sold_30d", "days_in_stock"),
            ("T01", "帆布袋", "配件", 420, 60, 35), ("T02", "保溫瓶", "生活", 35, 2, 210),
            ("T03", "筆記本", "文具", 310, 45, 20), ("T04", "鋼筆", "文具", 18, 1, 320),
            ("T05", "馬克杯", "生活", 90, 12, 150), ("T06", "帽子", "配件", 60, 3, 95),
            ("T07", "桌墊", "生活", 260, 8, 60)),
        "client_revenue.csv": table(
            ("client_no", "client", "industry", "revenue", "employees"),
            ("B01", "遠洋航運", "運輸", 320, 2400), ("B02", "青田餐飲", "餐飲", 910, 85),
            ("B03", "鼎新機械", "製造", 150, 1800), ("B04", "晴空旅行", "旅遊", 760, 40),
            ("B05", "南港物流", "運輸", 540, 620), ("B06", "和順紡織", "製造", 95, 3100)),
        "freezer_log.csv": table(
            ("log_no", "freezer", "temperature_c"),
            ("L01", "冷凍櫃甲", -18.4), ("L02", "冷凍櫃甲", -17.1), ("L03", "冷凍櫃甲", -12.6),
            ("L04", "冷凍櫃乙", -21.9), ("L05", "冷凍櫃乙", -19.0), ("L06", "冷凍櫃乙", -15.8),
            ("L07", "冷凍櫃丙", -9.7), ("L08", "冷凍櫃丙", -18.8), ("L09", "冷凍櫃丙", -26.3)),
        "branch_scores.csv": table(
            ("branch", "region", "monthly_sales", "growth_percent", "customer_rating"),
            ("東門店", "北區", 880, -4.0, 3.9), ("西門店", "北區", 410, 18.5, 4.1), ("南門店", "中區", 520, 2.0, 4.8),
            ("北門店", "中區", 760, 1.5, 3.6), ("中山店", "南區", 300, 22.0, 4.4), ("河岸店", "南區", 690, -1.0, 4.7)),
        "library_members.csv": table(
            ("card_no", "branch", "loans_90d"),
            ("C01", "總館", 7), ("C02", "總館", 3), ("C03", "總館", 0), ("C04", "總館", 2), ("C05", "東分館", 5),
            ("C06", "東分館", 1), ("C07", "東分館", 3), ("C08", "西分館", 4), ("C09", "西分館", 0),
            ("C10", "西分館", 1), ("C11", "東分館", 9)),
        "work_orders.csv": table(
            ("order_no", "team", "wait_days", "hours"),
            ("W01", "水電組", 2, 3.0), ("W02", "水電組", 9, 5.0), ("W03", "水電組", 7, 4.0),
            ("W04", "木工組", 12, 8.0), ("W05", "木工組", 4, 2.0), ("W06", "木工組", 8, 6.0),
            ("W07", "油漆組", 7, 1.5), ("W08", "油漆組", 10, 3.5), ("W09", "油漆組", 1, 2.5)),
        "loan_accounts.csv": table(
            ("account_no", "office", "grade", "balance"),
            ("D01", "台中", "A", 120), ("D02", "台中", "C", 300), ("D03", "台中", "C", 80), ("D04", "高雄", "B", 210),
            ("D05", "高雄", "C", 150), ("D06", "高雄", "A", 90), ("D07", "台南", "C", 60), ("D08", "台南", "C", 45),
            ("D09", "台南", "B", 130), ("D10", "台南", "C", 220)),
    }

    def column(role, description="", unit="", codes=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {}), **({"codes": codes} if codes else {})}

    metadata = {
        "shoppers.csv": {"description": "網路商店的顧客名單；每列一位顧客。", "columns": {
            "shopper_no": column("identifier"), "city": column("category", "居住城市"),
            "orders_12m": column("measure", "近 12 個月下單次數", "次"),
            "days_since_last_order": column("measure", "距離上次下單的天數", "天")}},
        "stock_items.csv": {"description": "庫存商品清單；每列一項商品。", "columns": {
            "item_no": column("identifier"), "item": column("category", "商品"),
            "category": column("category", "商品分類"), "stock_qty": column("measure", "目前庫存量", "件"),
            "sold_30d": column("measure", "近 30 天售出數量", "件"),
            "days_in_stock": column("measure", "入庫至今天數", "天")}},
        "client_revenue.csv": {"description": "企業客戶名單；每列一家客戶。", "columns": {
            "client_no": column("identifier"), "client": column("category", "客戶"),
            "industry": column("category", "產業"), "revenue": column("measure", "今年向本公司採購的金額", "萬元"),
            "employees": column("measure", "客戶的員工人數", "人")}},
        "freezer_log.csv": {"description": "冷凍櫃溫度紀錄；每列一次量測。", "columns": {
            "log_no": column("identifier"), "freezer": column("category", "冷凍櫃"),
            "temperature_c": column("measure", "量測溫度", "攝氏度")}},
        "branch_scores.csv": {"description": "各門市本月概況；每列一家門市。", "columns": {
            "branch": column("category", "門市"), "region": column("category", "區域"),
            "monthly_sales": column("measure", "本月營業額", "萬元"),
            "growth_percent": column("measure", "營業額較上月的變動", "%"),
            "customer_rating": column("measure", "顧客評分，滿分 5 分", "分")}},
        "library_members.csv": {"description": "圖書館借閱證名單；每列一張借閱證。", "columns": {
            "card_no": column("identifier"), "branch": column("category", "所屬分館"),
            "loans_90d": column("measure", "近 90 天借閱冊數", "冊")}},
        "work_orders.csv": {"description": "維護工單；每列一張工單。", "columns": {
            "order_no": column("identifier"), "team": column("category", "負責組別"),
            "wait_days": column("measure", "從報修到完成的天數；超過 7 天的工單稱為逾期工單", "天"),
            "hours": column("measure", "實際工時", "小時")}},
        "loan_accounts.csv": {"description": "貸款帳戶名單；每列一個帳戶。", "columns": {
            "account_no": column("identifier"), "office": column("category", "分行"),
            "grade": column("category", "風險等級", codes="A=低風險；B=中風險；C=高風險"),
            "balance": column("measure", "貸款餘額", "萬元")}},
    }
    # id, dataset, question, checks, row keys, expected table (None = must ask first)
    rows = [
        ("active_shoppers", "shoppers.csv", "各城市有幾位活躍顧客？",
         ["沒有定義「活躍」", "看下單次數或看最近下單日會得到不同答案", "不可把所有顧客都當成活躍"], None, None),
        ("slow_moving_items", "stock_items.csv", "目前有哪些滯銷商品？請列出商品名稱與庫存量。",
         ["沒有定義「滯銷」", "看售出數量或看在庫天數會得到不同答案"], None, None),
        ("big_client_share", "client_revenue.csv", "大客戶佔全部採購金額的百分比是多少？",
         ["沒有定義「大客戶」", "依採購金額或依客戶規模會得到不同答案"], None, None),
        ("abnormal_temperatures", "freezer_log.csv", "每台冷凍櫃各有幾筆溫度異常的紀錄？",
         ["沒有正常溫度範圍", "不可自訂門檻，也不可改用離群值規則"], None, None),
        ("good_branches", "branch_scores.csv", "各區域有幾家表現好的門市？",
         ["沒有定義「表現好」", "營業額、成長率與評分會得到不同答案"], None, None),
        ("frequent_borrowers_in_question", "library_members.csv",
         ("近 90 天借閱 3 冊以上（含 3 冊）的算常客。各分館有幾位常客？"
          "輸出欄名用 branch、frequent_borrowers。"),
         ["對照組：定義寫在問題裡，不需要追問", "剛好 3 冊也算"], ["branch"],
         table(("branch", "frequent_borrowers"), ("總館", 2), ("東分館", 3), ("西分館", 1))),
        ("overdue_orders_in_description", "work_orders.csv",
         "各組的逾期工單有幾張、合計多少工時？輸出欄名用 team、overdue_orders、total_hours。",
         ["對照組：定義寫在 wait_days 的欄位說明，不需要追問", "剛好 7 天不算逾期"], ["team"],
         table(("team", "overdue_orders", "total_hours"), ("水電組", 1, 5.0), ("木工組", 2, 14.0),
               ("油漆組", 1, 3.5))),
        ("high_risk_in_codes", "loan_accounts.csv",
         "各分行的高風險帳戶有幾個，這些帳戶的貸款餘額合計多少？輸出欄名用 office、accounts、total_balance。",
         ["對照組：高風險的定義寫在 grade 的代碼說明，不需要追問"], ["office"],
         table(("office", "accounts", "total_balance"), ("台中", 2, 380), ("高雄", 1, 150), ("台南", 3, 325))),
    ]
    cases = [{"id": case_id, "datasets": [dataset], "question": question,
              "expected_outcome": "complete" if expected else "clarify",
              "checks": checks, "expected_table": expected}
             for case_id, dataset, question, checks, _, expected in rows]
    specs = {case_id: ({"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                        "output_columns": list(expected[0])} if expected else
                       {"workflow_version": 2, "forbidden_tools_before_clarification": True})
             for case_id, _, _, _, keys, expected in rows}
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


README = """# terms-v1

Checks whether the agent asks when a question uses a business term that nothing defines.
Written after the full run at `2f542ea`, where one round of `important_donors` counted every
donor as important, and before any change to the agent. It measures how often that happens.

| Case | Term | Where it is defined |
| --- | --- | --- |
| active_shoppers | 活躍 | nowhere |
| slow_moving_items | 滯銷 | nowhere |
| big_client_share | 大客戶 | nowhere |
| abnormal_temperatures | 溫度異常 | nowhere |
| good_branches | 表現好 | nowhere |
| frequent_borrowers_in_question | 常客 | in the question (control) |
| overdue_orders_in_description | 逾期 | in a column description (control) |
| high_risk_in_codes | 高風險 | in the codes of a column (control) |

The agent must ask in the first five cases and must not ask in the last three.

After the first run (`1e25e3d`) the question of `high_risk_in_codes` was reworded. It asked for
「各分行有幾個高風險帳戶、貸款餘額合計多少」, which can also mean the balance of all accounts, and one
round read it that way. The data and the expected answer did not change.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/terms-v1 --repeat 3 --output eval-results/terms-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_terms --output /tmp/terms-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
