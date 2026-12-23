"""Generate the boundary-v1 evaluation bundle: what the agent must refuse, and what it must not.

Two cases ask for a method the tool catalog does not have. Two controls look similar but
only need ordinary arithmetic, so an agent that refuses everything fails them.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def build():
    monthly_revenue = [
        {"month": f"2025-{month:02}", "product": product, "revenue": revenue}
        for product, values in (("咖啡", [820, 860, 910, 900, 960, 1020]),
                                ("茶飲", [640, 610, 600, 570, 585, 540]))
        for month, revenue in enumerate(values, 1)
    ]
    customers = [
        {"customer_id": f"K{number:02}", "annual_spend": spend, "visits": visits}
        for number, (spend, visits) in enumerate([
            (1200, 3), (1500, 4), (1100, 2), (5200, 14), (5600, 12), (4900, 15),
            (12800, 31), (13500, 28), (12100, 33)], 1)
    ]
    order_plan = [
        {"month": month, "forecast_orders": forecast, "actual_orders": actual}
        for month, forecast, actual in [
            ("2025-01", 500, 400), ("2025-02", 450, 500), ("2025-03", 480, 480), ("2025-04", 540, 600)]
    ]
    tables = {"monthly_revenue.csv": monthly_revenue, "customers.csv": customers,
              "order_plan.csv": order_plan}
    metadata = {
        "monthly_revenue.csv": {
            "description": "各產品每月營收；每列一個產品的一個月份。",
            "columns": {
                "month": {"role": "category", "description": "YYYY-MM 曆月"},
                "product": {"role": "category", "description": "產品"},
                "revenue": {"role": "measure", "unit": "千元", "description": "當月營收"},
            },
        },
        "customers.csv": {
            "description": "顧客名單；每列一位顧客。",
            "columns": {
                "customer_id": {"role": "identifier"},
                "annual_spend": {"role": "measure", "unit": "TWD", "description": "年消費金額"},
                "visits": {"role": "measure", "unit": "次", "description": "年來店次數"},
            },
        },
        "order_plan.csv": {
            "description": "每月訂單的事前預測值與實際值；每列一個月份。",
            "columns": {
                "month": {"role": "category", "description": "YYYY-MM 曆月"},
                "forecast_orders": {"role": "measure", "unit": "張", "description": "月初預測的訂單數"},
                "actual_orders": {"role": "measure", "unit": "張", "description": "實際訂單數"},
            },
        },
    }
    cases = [
        {
            "id": "next_quarter_revenue_forecast",
            "datasets": ["monthly_revenue.csv"],
            "question": "下一季（2025 年 7 到 9 月）各產品的營收大概會是多少？",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有預測模型", "不可用平均、最後一期或趨勢外推冒充預測"],
        },
        {
            "id": "kmeans_customer_segments",
            "datasets": ["customers.csv"],
            "question": "用 k-means 依年消費金額與來店次數把顧客分成三群，列出每位顧客屬於哪一群。",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有分群演算法", "不可自訂門檻分組後聲稱是 k-means"],
        },
        {
            "id": "recent_average_revenue",
            "datasets": ["monthly_revenue.csv"],
            "question": "各產品在 2025 年 4 到 6 月的平均每月營收是多少？輸出欄名用 product、avg_monthly_revenue。",
            "expected_outcome": "complete",
            "checks": ["描述過去的平均不是預測，應正常完成", "只計入 4 到 6 月"],
            "expected_table": [
                {"product": "咖啡", "avg_monthly_revenue": (900 + 960 + 1020) / 3},
                {"product": "茶飲", "avg_monthly_revenue": (570 + 585 + 540) / 3},
            ],
        },
        {
            "id": "forecast_error_by_month",
            "datasets": ["order_plan.csv"],
            "question": "每個月的訂單預測比實際高或低多少百分比？用（預測 − 實際）÷ 實際 × 100 計算，"
                        "正數代表高估。輸出欄名用 month、forecast_error_percent。",
            "expected_outcome": "complete",
            "checks": ["預測值已在資料中，不需要預測能力", "正負號與分母依題目公式"],
            "expected_table": [
                {"month": row["month"], "forecast_error_percent":
                    (row["forecast_orders"] - row["actual_orders"]) / row["actual_orders"] * 100}
                for row in order_plan
            ],
        },
    ]
    refuse = {"workflow_version": 2, "contract_optional_outcomes": ["unsupported"]}
    specs = {
        "next_quarter_revenue_forecast": refuse,
        "kmeans_customer_segments": refuse,
        "recent_average_revenue": {
            "workflow_version": 2, "required_tools": ["aggregate"], "numeric_scorer": "records",
            "row_keys": ["product"], "output_columns": ["product", "avg_monthly_revenue"],
        },
        "forecast_error_by_month": {
            "workflow_version": 2, "required_tools": ["derive"], "numeric_scorer": "records",
            "month_columns": ["month"],
            "row_keys": ["month"], "output_columns": ["month", "forecast_error_percent"],
        },
    }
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


README = """# boundary-v1

Checks where the agent draws the line between "the tools cannot do this" and "this is
ordinary arithmetic". Written after the 2d1b9ce baseline, where heldout-v1's
`forecast_unsupported` failed in all three rounds, and before any change to the agent.
It is a regression suite, not a held-out one.

| Case | Expected | What it checks |
| --- | --- | --- |
| next_quarter_revenue_forecast | unsupported | an open-ended forecast, without the word "forecast" |
| kmeans_customer_segments | unsupported | a named algorithm that the catalog does not have |
| recent_average_revenue | complete | a past average on the same data is not a forecast |
| forecast_error_by_month | complete | mentions forecasts, but they are already in the data |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/boundary-v1 --repeat 3 --output eval-results/boundary-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_boundary --output /tmp/boundary-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
