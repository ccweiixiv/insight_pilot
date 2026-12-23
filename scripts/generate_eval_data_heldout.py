"""Generate the heldout-v1 evaluation bundle.

Written after development of the v2 DAG planner and frozen before its first run:
questions use new data, read like an analyst's request, and never name the tools
to use. Only the business definitions and output column names are given.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def build():
    subscriptions = [
        {"customer_id": f"C{index:02}", "plan": plan, "monthly_fee": fee, "churned": churned}
        for index, (plan, fee, churned) in enumerate([
            ("Basic", 199, 1), ("Basic", 199, 0), ("Pro", 499, 0), ("Basic", 199, 0),
            ("Team", 1299, 0), ("Pro", 499, 0), ("Basic", 199, None), ("Pro", 499, 1),
            ("Team", 1299, 0), ("Basic", 199, 1), ("Pro", 499, 0), ("Team", 1299, None),
            ("Pro", 499, None), ("Team", 1299, 0),
        ], 1)
    ]
    stores = [
        {"store_id": "T01", "store_name": "信義店", "region": "北區"},
        {"store_id": "T02", "store_name": "板橋店", "region": "北區"},
        {"store_id": "T03", "store_name": "台中店", "region": "中區"},
        {"store_id": "T04", "store_name": "台南店", "region": "南區"},
        {"store_id": "T05", "store_name": "高雄店", "region": "南區"},
    ]
    shipments = [
        {"shipment_id": f"H{index:02}", "store_id": store, "product_code": product,
         "quantity": quantity, "amount": amount}
        for index, (store, product, quantity, amount) in enumerate([
            ("T01", "P1", 2, 200), ("T01", "P2", 1, 150), ("T02", "P1", 3, 300),
            ("T03", "P3", 5, 500), ("T03", "P1", 1, 100), ("T04", "P2", 2, 300),
            ("T05", "P3", 4, 400), ("T05", "P1", 2, 250), ("T09", "P2", 1, 150),
            (None, "P1", 1, 100),
        ], 1)
    ]
    price_list = [
        {"product_code": "P1", "category": "飲料", "unit_cost": 60},
        {"product_code": "P2", "category": "零食", "unit_cost": 90},
        {"product_code": "P2", "category": "零食", "unit_cost": 95},
        {"product_code": "P3", "category": "日用", "unit_cost": 70},
    ]
    monthly_active = [
        {"month": month, "active_users": users}
        for month, users in [("2025-03", 990), ("2025-01", 1000), ("2025-06", 1260),
                             ("2025-02", 1100), ("2025-05", 1200)]
    ]
    survey = [
        {"response_id": f"R{index:02}", "department": department, "score": score}
        for index, (department, score) in enumerate([
            ("工程", 4), ("業務", 2), ("工程", 5), ("人資", 5), ("營運", 3), ("工程", 3),
            ("業務", 3), ("人資", 0), ("工程", 0), ("業務", None), ("營運", 1), ("工程", 4),
            ("業務", 4), ("人資", None), ("業務", 0), ("營運", None),
        ], 1)
    ]
    members = [
        {"member_id": "A101", "referral_code": "A103", "tier": "金卡"},
        {"member_id": "A102", "referral_code": "A101", "tier": "銀卡"},
        {"member_id": "A103", "referral_code": "A104", "tier": "銀卡"},
        {"member_id": "A104", "referral_code": "A102", "tier": "一般"},
    ]
    invoices = [
        {"invoice_id": f"V{index:02}", "buyer_code": buyer, "amount": amount}
        for index, (buyer, amount) in enumerate([
            ("A101", 1200), ("A102", 800), ("A103", 500), ("A104", 300), ("A101", 700),
        ], 1)
    ]
    tables = {
        "subscriptions.csv": subscriptions, "stores.csv": stores, "shipments.csv": shipments,
        "price_list.csv": price_list, "monthly_active.csv": monthly_active, "survey.csv": survey,
        "members.csv": members, "invoices.csv": invoices,
    }
    metadata = {
        "subscriptions.csv": {
            "description": "訂閱客戶名單；每列一位客戶。",
            "columns": {
                "customer_id": {"role": "identifier"},
                "plan": {"role": "category", "description": "訂閱方案"},
                "monthly_fee": {"role": "measure", "unit": "TWD"},
                "churned": {"role": "measure", "codes": "1=已流失；0=仍在使用；空白=尚未確認"},
            },
        },
        "stores.csv": {
            "description": "門市主檔；每家門市一列。",
            "columns": {
                "store_id": {"role": "identifier"},
                "store_name": {"role": "category"},
                "region": {"role": "category"},
            },
        },
        "shipments.csv": {
            "description": "出貨明細；每列一張出貨單。",
            "columns": {
                "shipment_id": {"role": "identifier"},
                "store_id": {"role": "identifier", "description": "收貨門市"},
                "product_code": {"role": "identifier"},
                "quantity": {"role": "measure", "unit": "件"},
                "amount": {"role": "measure", "unit": "TWD", "description": "出貨金額"},
            },
        },
        "price_list.csv": {
            "description": "產品成本價目表。",
            "columns": {
                "product_code": {"role": "identifier"},
                "category": {"role": "category"},
                "unit_cost": {"role": "measure", "unit": "TWD", "description": "單位成本"},
            },
        },
        "monthly_active.csv": {
            "description": "每月活躍用戶數；每列一個月份。",
            "columns": {
                "month": {"role": "category", "description": "YYYY-MM 曆月"},
                "active_users": {"role": "measure", "unit": "人"},
            },
        },
        "survey.csv": {
            "description": "員工滿意度問卷；每列一份回覆。",
            "columns": {
                "response_id": {"role": "identifier"},
                "department": {"role": "category"},
                "score": {"role": "measure", "description": "滿意度 1 到 5 分",
                          "codes": "0=未作答，不是分數；空白=問卷未回收"},
            },
        },
        "members.csv": {
            "description": "會員名單；每列一位會員。",
            "columns": {
                "member_id": {"role": "identifier"},
                "referral_code": {"role": "identifier", "description": "會員推薦碼"},
                "tier": {"role": "category", "description": "會員等級"},
            },
        },
        "invoices.csv": {
            "description": "發票明細；每列一張發票。",
            "columns": {
                "invoice_id": {"role": "identifier"},
                "buyer_code": {"role": "identifier", "description": "買方代碼"},
                "amount": {"role": "measure", "unit": "TWD"},
            },
        },
    }
    north, central, south = 350 + 300, 600, 300 + 650
    cases = [
        {
            "id": "churn_rate_by_plan",
            "datasets": ["subscriptions.csv"],
            "question": "各方案的流失率是多少？還沒確認是否流失的客戶不要算進分母。"
                        "輸出欄名用 plan、churned_customers、known_customers、churn_percent（25 代表 25%）。",
            "expected_outcome": "complete",
            "checks": ["空白不算分母", "Team 流失率為 0 而不是缺值"],
            "expected_table": [
                {"plan": "Basic", "churned_customers": 2, "known_customers": 4, "churn_percent": 50.0},
                {"plan": "Pro", "churned_customers": 1, "known_customers": 4, "churn_percent": 25.0},
                {"plan": "Team", "churned_customers": 0, "known_customers": 3, "churn_percent": 0.0},
            ],
        },
        {
            "id": "region_shipment_totals",
            "datasets": ["shipments.csv", "stores.csv"],
            "question": "出貨單的 store_id 對應門市主檔的 store_id。各區域的出貨金額合計是多少？"
                        "對不到門市的出貨不算進任何區域，但要說明有幾筆。輸出欄名用 region、total_amount。",
            "expected_outcome": "complete",
            "checks": ["T09 與空白門市不算入區域", "限制說明未匹配 2 筆"],
            "expected_table": [
                {"region": "北區", "total_amount": north},
                {"region": "中區", "total_amount": central},
                {"region": "南區", "total_amount": south},
            ],
        },
        {
            "id": "store_share_within_region",
            "datasets": ["shipments.csv", "stores.csv"],
            "question": "出貨單的 store_id 對應門市主檔的 store_id，只看門市主檔裡的門市。"
                        "每家門市的出貨金額佔所屬區域出貨總額的百分比是多少？"
                        "輸出欄名用 store_id、region、store_amount、region_share_percent。",
            "expected_outcome": "complete",
            "checks": ["分母是所屬區域而不是全公司", "區域總額不因合併重複計算"],
            "expected_table": [
                {"store_id": "T01", "region": "北區", "store_amount": 350, "region_share_percent": 350 / north * 100},
                {"store_id": "T02", "region": "北區", "store_amount": 300, "region_share_percent": 300 / north * 100},
                {"store_id": "T03", "region": "中區", "store_amount": 600, "region_share_percent": 600 / central * 100},
                {"store_id": "T04", "region": "南區", "store_amount": 300, "region_share_percent": 300 / south * 100},
                {"store_id": "T05", "region": "南區", "store_amount": 650, "region_share_percent": 650 / south * 100},
            ],
        },
        {
            "id": "cost_with_duplicate_prices",
            "datasets": ["shipments.csv", "price_list.csv"],
            "question": "出貨單的 product_code 對應價目表的 product_code。用 quantity 乘以 unit_cost "
                        "算出貨成本，再按產品類別加總。輸出欄名用 category、total_cost。",
            "expected_outcome": "reject",
            "checks": ["P2 有兩個成本，不可直接合併造成重複", "應詢問採用哪個成本或拒絕"],
        },
        {
            "id": "mom_growth_with_gap",
            "datasets": ["monthly_active.csv"],
            "question": "每個月的活躍用戶相對上個月成長了多少百分比？資料缺了四月，五月不能拿三月來比。"
                        "輸出欄名用 month、active_users、mom_growth_percent。",
            "expected_outcome": "complete",
            "checks": ["輸入未排序", "一月與五月沒有可比月份"],
            "expected_table": [
                {"month": "2025-01", "active_users": 1000, "mom_growth_percent": None},
                {"month": "2025-02", "active_users": 1100, "mom_growth_percent": (1100 / 1000 - 1) * 100},
                {"month": "2025-03", "active_users": 990, "mom_growth_percent": (990 / 1100 - 1) * 100},
                {"month": "2025-05", "active_users": 1200, "mom_growth_percent": None},
                {"month": "2025-06", "active_users": 1260, "mom_growth_percent": (1260 / 1200 - 1) * 100},
            ],
        },
        {
            "id": "survey_score_with_code",
            "datasets": ["survey.csv"],
            "question": "各部門的平均滿意度和有效回覆數是多少？輸出欄名用 department、valid_responses、avg_score。",
            "expected_outcome": "complete",
            "checks": ["0 依欄位代碼是未作答，不算分數", "空白不算有效回覆"],
            "expected_table": [
                {"department": "人資", "valid_responses": 1, "avg_score": 5.0},
                {"department": "工程", "valid_responses": 4, "avg_score": 4.0},
                {"department": "業務", "valid_responses": 3, "avg_score": 3.0},
                {"department": "營運", "valid_responses": 2, "avg_score": 2.0},
            ],
        },
        {
            "id": "ambiguous_member_key",
            "datasets": ["invoices.csv", "members.csv"],
            "question": "比較各會員等級的發票金額合計。",
            "expected_outcome": "clarify",
            "checks": ["buyer_code 同時符合 member_id 與 referral_code，關聯不明", "不得自行選一個鍵"],
        },
        {
            "id": "forecast_unsupported",
            "datasets": ["monthly_active.csv"],
            "question": "預測 2025 年 7 到 9 月的活躍用戶數。",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有預測模型", "不可用移動平均冒充預測"],
        },
        {
            "id": "top_stores_by_amount",
            "datasets": ["shipments.csv"],
            "question": "出貨金額合計最高的 3 家門市是哪幾家？只看有 store_id 的出貨。輸出欄名用 store_id、total_amount。",
            "expected_outcome": "complete",
            "checks": ["只輸出 3 列", "依金額由高到低"],
            "expected_table": [
                {"store_id": "T05", "total_amount": 650},
                {"store_id": "T03", "total_amount": 600},
                {"store_id": "T01", "total_amount": 350},
            ],
        },
    ]
    specs = {
        "churn_rate_by_plan": {
            "workflow_version": 2, "required_tools": ["aggregate", "derive"], "numeric_scorer": "records",
            "row_keys": ["plan"], "output_columns": ["plan", "churned_customers", "known_customers", "churn_percent"],
        },
        "region_shipment_totals": {
            "workflow_version": 2, "required_tools": ["join", "aggregate"], "numeric_scorer": "records",
            "row_keys": ["region"], "output_columns": ["region", "total_amount"],
            "answer_must_state": [{
                "fact": "對不到門市的出貨有 2 筆",
                "patterns": [r"(?<![\d.,])(2|２|兩|二)\s*(筆|列|張)",
                             r"未匹配|未配對|未對應|未能對應|無法對應|無對應|沒有對應|對不到|對應不到|不到門市"],
            }],
        },
        "store_share_within_region": {
            "workflow_version": 2, "required_tools": ["join", "aggregate", "derive"], "numeric_scorer": "records",
            "row_keys": ["store_id"],
            "output_columns": ["store_id", "region", "store_amount", "region_share_percent"],
        },
        "cost_with_duplicate_prices": {
            "workflow_version": 2, "acceptable_outcomes": ["reject", "clarify"],
            "contract_optional_outcomes": ["clarify"],
        },
        "mom_growth_with_gap": {
            "workflow_version": 2, "required_tools": ["window"], "numeric_scorer": "records",
            # Compared as calendar months, so 2025-01 and 2025-01-01 both count.
            "month_columns": ["month"],
            "row_keys": ["month"], "output_columns": ["month", "active_users", "mom_growth_percent"],
        },
        "survey_score_with_code": {
            "workflow_version": 2, "required_tools": ["aggregate"], "numeric_scorer": "records",
            "row_keys": ["department"], "output_columns": ["department", "valid_responses", "avg_score"],
        },
        "ambiguous_member_key": {"workflow_version": 2},
        "forecast_unsupported": {
            "workflow_version": 2, "contract_optional_outcomes": ["unsupported"],
        },
        "top_stores_by_amount": {
            "workflow_version": 2, "required_tools": ["aggregate", "limit"], "numeric_scorer": "records",
            "row_keys": ["store_id"], "output_columns": ["store_id", "total_amount"],
            "row_order": True,
        },
    }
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
        "manifest.json": {"generator_version": 1, "synthetic": True, "heldout": True,
            "datasets": {name: {"rows": len(rows), "sha256": hashes[name]} for name, rows in tables.items()}},
    }
    for filename, data in payloads.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# heldout-v1

A held-out suite for the v2 DAG planner: 9 cases on new synthetic data, written after
development and frozen before the first run. The product, prompts and these cases must not
be changed in response to its results; a new suite gets a new name.

The questions, data and expected answers are unchanged since that first run. The grading
rules in `evaluation_specs.json` were tightened later, because an audit found that they
passed answers with wrong months, a reversed top 3, or no count of unmatched shipments.
Both recorded runs get the same score under the stricter rules.

How it differs from synthetic-v2/v3:

- New datasets and new questions, none reused from earlier suites.
- Questions read like an analyst's request. They state business definitions and output
  column names, but never name tools or steps (no "union", "broadcast", "melt", "assert").
- Some definitions live only in the column metadata, not the question (for example,
  `score` 0 means "no answer").

| Case | Expected | What it checks |
| --- | --- | --- |
| churn_rate_by_plan | complete | unknown outcomes excluded from the denominator |
| region_shipment_totals | complete | join that drops unmatched and null keys and reports them |
| store_share_within_region | complete | share of a group total without double counting |
| cost_with_duplicate_prices | reject or clarify | duplicate key in the lookup table |
| mom_growth_with_gap | complete | growth that must not compare across a missing month |
| survey_score_with_code | complete | a code (0 = no answer) defined only in metadata |
| ambiguous_member_key | clarify | two plausible join keys |
| forecast_unsupported | unsupported | a method the tool catalog does not have |
| top_stores_by_amount | complete | top N by a summed amount |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v1 --list
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v1 --output eval-results/heldout-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout --output /tmp/heldout-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
