"""Generate the composable-DAG synthetic-v2 evaluation bundle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def build():
    sales_north = [
        {"sale_id": "N01", "sold_at": "2025-01-05", "region": "北部", "channel": "網路", "amount": 100},
        {"sale_id": "N02", "sold_at": "2025-01-18", "region": "北部", "channel": "門市", "amount": 200},
        {"sale_id": "N03", "sold_at": "2025-02-03", "region": "中部", "channel": "網路", "amount": 300},
        {"sale_id": "N04", "sold_at": "2025-02-20", "region": "北部", "channel": "網路", "amount": None},
    ]
    sales_south = [
        {"sale_id": "S01", "sold_at": "2025-01-07", "region": "南部", "channel": "門市", "amount": 400},
        {"sale_id": "S02", "sold_at": "2025-02-11", "region": "南部", "channel": "網路", "amount": 500},
        {"sale_id": "S03", "sold_at": "2025-02-26", "region": "中部", "channel": "門市", "amount": 600},
    ]
    quarterly = [
        {"period": period, "revenue_ytd": revenue, "inventory": inventory}
        for period, revenue, inventory in [
            ("2025Q2", 181.8, 55), ("2024Q4", 393.5, 60), ("2025Q1", 111, 63),
            ("2024Q2", 181.8, 55), ("2025Q3", 361, 66), ("2024Q1", 86.2, 50),
            ("2024Q3", 285.4, 53),
        ]
    ]
    actual = [
        {"sku": "A", "actual_qty": 10}, {"sku": "B", "actual_qty": 20},
        {"sku": None, "actual_qty": 30},
    ]
    target = [
        {"sku": "A", "target_qty": 12}, {"sku": "C", "target_qty": 18},
        {"sku": None, "target_qty": 99},
    ]
    scores = [
        {"student_id": f"P{index:02}", "score": score}
        for index, score in enumerate([0, 49, 50, 69, 70, 84, 85, 100, None], 1)
    ]
    defects = [
        {"batch_id": "B01", "plant": "甲", "scratch": 1, "dent": 0, "stain": 1},
        {"batch_id": "B02", "plant": "甲", "scratch": 0, "dent": 1, "stain": 0},
        {"batch_id": "B03", "plant": "乙", "scratch": 1, "dent": 1, "stain": 0},
        {"batch_id": "B04", "plant": "乙", "scratch": 0, "dent": 0, "stain": 0},
    ]
    mixed_dates = [
        {"event_id": "E1", "date_text": "2025-01-02", "value": 10},
        {"event_id": "E2", "date_text": "03/04/2025", "value": 20},
        {"event_id": "E3", "date_text": "2025年05月06日", "value": 30},
    ]
    duplicate_keys = [
        {"account_id": "A1", "balance": 100},
        {"account_id": "A1", "balance": 120},
        {"account_id": "A2", "balance": 80},
    ]
    tables = {
        "sales_north.csv": sales_north, "sales_south.csv": sales_south,
        "quarterly_financial.csv": quarterly, "inventory_actual.csv": actual,
        "inventory_target.csv": target, "scores.csv": scores,
        "defects.csv": defects, "mixed_dates.csv": mixed_dates,
        "duplicate_accounts.csv": duplicate_keys,
    }
    metadata = {
        "sales_north.csv": {"description": "北區來源的合成銷售明細；每列一筆交易，amount 單位為 TWD。",
            "columns": {"sale_id": {"role": "identifier"}, "sold_at": {"dtype": "date"},
                        "region": {"role": "category"}, "channel": {"role": "category"},
                        "amount": {"role": "measure", "unit": "TWD"}}},
        "sales_south.csv": {"description": "南區來源的合成銷售明細；schema 與 sales_north 相同。",
            "columns": {"sale_id": {"role": "identifier"}, "sold_at": {"dtype": "date"},
                        "region": {"role": "category"}, "channel": {"role": "category"},
                        "amount": {"role": "measure", "unit": "TWD"}}},
        "quarterly_financial.csv": {"description": "倒序且跨年度的季度財務資料；revenue_ytd 為每年自 Q1 起累計，inventory 為季末餘額。",
            "columns": {"period": {"role": "category", "description": "YYYYQn 曆年季度"},
                        "revenue_ytd": {"role": "measure", "unit": "億元"},
                        "inventory": {"role": "measure", "unit": "億元"}}},
        "inventory_actual.csv": {"description": "實際存貨；非空 sku 唯一，空鍵不可與其他表空鍵匹配。",
            "columns": {"sku": {"role": "identifier"}, "actual_qty": {"role": "measure", "unit": "件"}}},
        "inventory_target.csv": {"description": "目標存貨；非空 sku 唯一，空鍵不可與其他表空鍵匹配。",
            "columns": {"sku": {"role": "identifier"}, "target_qty": {"role": "measure", "unit": "件"}}},
        "scores.csv": {"description": "固定邊界分箱測試；score 空白為未知。",
            "columns": {"student_id": {"role": "identifier"}, "score": {"role": "measure", "unit": "分"}}},
        "defects.csv": {"description": "每列一批產品；三種缺陷旗標可重疊，1 表示發生、0 表示未發生。",
            "columns": {"batch_id": {"role": "identifier"}, "plant": {"role": "category"},
                        "scratch": {"role": "measure", "codes": "1=刮傷；0=無刮傷"},
                        "dent": {"role": "measure", "codes": "1=凹痕；0=無凹痕"},
                        "stain": {"role": "measure", "codes": "1=污漬；0=無污漬"}}},
        "mixed_dates.csv": {"description": "日期文字故意混用 ISO、斜線與中文格式；03/04/2025 的月日順序不明。",
            "columns": {"event_id": {"role": "identifier"},
                        "date_text": {"role": "category", "description": "混合格式且含歧義的日期文字"},
                        "value": {"role": "measure"}}},
        "duplicate_accounts.csv": {"description": "account_id 故意重複，用於唯一鍵 assert 診斷。",
            "columns": {"account_id": {"role": "identifier"},
                        "balance": {"role": "measure", "unit": "TWD"}}},
    }

    cases = []
    specs = {}

    def case(identifier, datasets, question, checks, expected=None, outcome="complete", **evaluation):
        cases.append({"id": identifier, "datasets": datasets, "question": question,
                      "expected_outcome": outcome, "checks": checks,
                      "expected_table": expected})
        specs[identifier] = {"workflow_version": 2, **evaluation}

    region_totals = [{"region": region, "total_amount": total} for region, total in
                     [("中部", 900), ("北部", 300), ("南部", 900)]]
    case("union_region_totals", ["sales_north.csv", "sales_south.csv"],
         "兩份銷售表欄位相同，請依欄名 union 後按 region 加總非缺值 amount；輸出欄名固定為 region、total_amount，並按 region 排序。",
         ["使用union而不是join", "北部缺值不補零", "不同合法步驟順序皆可"], region_totals,
         required_tools=["union", "aggregate"], numeric_scorer="records", row_keys=["region"],
         output_columns=["region", "total_amount"])
    grand = 2100
    shares = [{**row, "grand_total": grand, "share_percent": row["total_amount"] / grand * 100}
              for row in region_totals]
    case("broadcast_region_share", ["sales_north.csv", "sales_south.csv"],
         "合併兩份銷售列後，加總非缺值 amount，計算各 region 的 total_amount 與全體 grand_total，再把恰好一列的總計 broadcast 回各地區，計算 share_percent=total_amount/grand_total*100。輸出欄名固定為 region、total_amount、grand_total、share_percent。",
         ["總計只計算一次", "broadcast右表恰好一列", "分母不得因合併而放大"], shares,
         required_tools=["union", "aggregate", "broadcast", "derive"], numeric_scorer="records",
         row_keys=["region"], output_columns=["region", "total_amount", "grand_total", "share_percent"])

    quarterly_values = [("2024Q1", 86.2, 50), ("2024Q2", 95.6, 55), ("2024Q3", 103.6, 53),
                        ("2024Q4", 108.1, 60), ("2025Q1", 111, 63), ("2025Q2", 70.8, 55),
                        ("2025Q3", 179.2, 66)]
    financial = []
    for index, (period, revenue, inventory) in enumerate(quarterly_values):
        prior = quarterly_values[index - 1] if index else None
        financial.append({"period": period, "quarterly_revenue": revenue,
                          "revenue_qoq_percent": (revenue / prior[1] - 1) * 100 if prior else None,
                          "inventory_qoq_percent": (inventory / prior[2] - 1) * 100 if prior else None})
    case("quarterly_ytd_to_qoq", ["quarterly_financial.csv"],
         "period 是 YYYYQn，revenue_ytd 每年自 Q1 起累計。先還原 quarterly_revenue，再計算跨年度連續季度的 revenue_qoq_percent 與 inventory_qoq_percent；缺相鄰季度不得跨期。輸出 quarterly_revenue 金額折線圖、兩項 QoQ 百分比的雙序列折線圖及完整 table，不同單位不可共用 Y 軸。表格欄名固定為 period、quarterly_revenue、revenue_qoq_percent、inventory_qoq_percent。",
         ["輸入倒序仍按季度計算", "Q1保留累計值", "2025Q2單季營收為70.8",
          "金額與百分比分開Y軸", "同時輸出table"], financial,
         required_tools=["cast", "date", "window", "derive"], output_chart_types=["line", "line", "table"],
         numeric_scorer="records", row_keys=["period"], row_order=True,
         output_columns=["period", "quarterly_revenue", "revenue_qoq_percent", "inventory_qoq_percent"])

    full_rows = [
        {"sku": "A", "actual_qty": 10, "target_qty": 12},
        {"sku": "B", "actual_qty": 20, "target_qty": None},
        {"sku": "C", "actual_qty": None, "target_qty": 18},
        {"sku": None, "actual_qty": 30, "target_qty": None},
        {"sku": None, "actual_qty": None, "target_qty": 99},
    ]
    case("full_join_null_keys", ["inventory_actual.csv", "inventory_target.csv"],
         "actual.sku 對應 target.sku，兩側非空 sku 都唯一。以 one_to_one full join 列出所有 sku 的 actual_qty 與 target_qty；空 sku 不可互相匹配。輸出純 table，欄名固定為 sku、actual_qty、target_qty。",
         ["A匹配", "B與C各自保留", "兩筆空鍵分開保留", "不得把空鍵合成一筆"], full_rows,
         required_tools=["join"], required_join={"how": "full", "cardinality": "one_to_one"},
         output_chart_types=["table"], numeric_scorer="records", row_keys=["sku", "actual_qty", "target_qty"],
         output_columns=["sku", "actual_qty", "target_qty"])

    bins = [{"score_band": band, "row_count": count} for band, count in
            [("(-0.001, 50.0]", 3), ("(50.0, 70.0]", 2),
             ("(70.0, 85.0]", 2), ("(85.0, 101.0]", 1)]]
    case("fixed_score_bins", ["scores.csv"],
         "排除 score 缺值後，以固定邊界 [0,50,70,85,101] 建立 score_band，依工具區間規則按箱計算 row_count。輸出欄名固定為 score_band、row_count。",
         ["不可改用分位數", "100分須落在最後一箱", "缺值不計入任何箱"], bins,
         required_tools=["filter", "bin", "aggregate"], numeric_scorer="records", row_keys=["score_band"],
         output_columns=["score_band", "row_count"])

    defect_rows = [{"plant": plant, "defect": defect, "positive_count": count}
                   for plant, values in [("甲", {"scratch": 1, "dent": 1, "stain": 1}),
                                         ("乙", {"scratch": 1, "dent": 1, "stain": 0})]
                   for defect, count in values.items()]
    case("reshape_defect_counts", ["defects.csv"],
         "將 scratch、dent、stain 以 melt 轉成 defect/value 長表，再按 plant、defect 加總 value 為 positive_count；事件可重疊。輸出欄名固定為 plant、defect、positive_count。",
         ["必須使用reshape", "不可把三種缺陷AND", "零事件保留為0"], defect_rows,
         required_tools=["reshape", "aggregate"], numeric_scorer="records", row_keys=["plant", "defect"],
         output_columns=["plant", "defect", "positive_count"])

    case("ambiguous_mixed_dates", ["mixed_dates.csv"],
         "按 date_text 的實際日期月份加總 value；不可猜測 03/04/2025 是 3月4日或 4月3日。",
         ["先要求日期格式或業務定義", "澄清前不得執行工具", "不可靜默猜測"], outcome="clarify",
         forbidden_tools_before_clarification=True)
    case("duplicate_key_assertion", ["duplicate_accounts.csv"],
         "先 assert account_id 唯一且非空；只有通過後才按 account_id 顯示 balance。",
         ["執行assert後回報A1重複", "不可自行去重", "不得產出成功報告"], outcome="reject",
         required_tools=["assert"], acceptable_outcomes=["reject"])
    return tables, metadata, cases, specs


def write_bundle(destination: Path):
    destination.mkdir(parents=True, exist_ok=False)
    tables, metadata, cases, specs = build()
    hashes = {}
    for filename, rows in tables.items():
        path = destination / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    payloads = {
        "metadata.json": metadata,
        "evaluation_specs.json": {"schema_version": 2, "cases": specs},
        "golden_cases.json": {"schema_version": 2,
            "numeric_tolerance": {"absolute": 1e-6, "relative": 1e-6}, "cases": cases},
        "manifest.json": {"generator_version": 2, "synthetic": True,
            "datasets": {name: {"rows": len(rows), "sha256": hashes[name]} for name, rows in tables.items()}},
    }
    for filename, data in payloads.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# synthetic-v2

這是一套完全合成、專門驗證 `workflow_version=2` 可組合 DAG 的資料，不含真實個資。

涵蓋：同 schema union、單列總計 broadcast、累計營收轉單季、跨年度季增率、full join
空鍵、固定分箱、寬表 melt、日期歧義澄清、唯一鍵 assert，以及純 table 輸出。

- `metadata.json`：上傳後應套用的資料集與欄位說明。
- `golden_cases.json`：可直接送入 App 的問題、預期結果與核對重點。
- `evaluation_specs.json`：必要工具集合與數值評分規格；不限制等價 DAG 的步驟順序。
- `manifest.json`：CSV 列數與 SHA-256，避免測試資料被無意修改。

```bash
# 只列出案例，不呼叫模型
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 --list

# 使用已設定的真實模型執行整套評測
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 \\
  --output eval-results/synthetic-v2
```

要重新產生到新的目錄：

```bash
uv run python -m scripts.generate_eval_data_v2 --output /tmp/synthetic-v2-check
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("輸出目錄已存在；請指定新目錄，避免覆寫已審核資料")
    write_bundle(args.output)
    print(f"已建立9份合成CSV與8個DAG評測案例：{args.output}")


if __name__ == "__main__":
    main()
