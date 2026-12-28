"""Generate the units-v1 evaluation bundle: questions that need one unit turned into another.

In the TWSE trial of 2026-12-28 one run in three divided 仟元 by 10,000 to get 億元, and both
reviews called it right, so a figure ten times too large was delivered. Seven cases convert a
unit; three controls do not, so always converting, or refusing every scale factor, fails them.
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
        "listed_revenue.csv": table(
            ("stock_no", "company", "industry", "revenue"),
            (3801, "海陽電子", "電子業", 5472000), (3802, "立山半導體", "電子業", 61830000),
            (3803, "和田食品", "食品業", 913000), (3804, "北辰航運", "航運業", 27405000),
            (3805, "安平塑膠", "塑膠業", 1268000)),
        "region_sales.csv": table(
            ("region", "store", "sales"),
            ("北區", "松江店", 734000), ("北區", "內湖店", 1281000), ("中區", "逢甲店", 466000),
            ("中區", "文心店", 398000), ("南區", "巨蛋店", 1507000), ("南區", "安平店", 252000)),
        "furniture_orders.csv": table(
            ("order_no", "channel", "amount"),
            ("F01", "門市", 38200), ("F02", "門市", 124600), ("F03", "網路", 9700), ("F04", "網路", 15300),
            ("F05", "門市", 56200), ("F06", "企業", 480500), ("F07", "企業", 319500)),
        "ministry_budget.csv": table(
            ("project_no", "department", "budget"),
            ("P1", "教育處", 185000), ("P2", "教育處", 42000), ("P3", "交通處", 1260000),
            ("P4", "交通處", 318000), ("P5", "衛生處", 97000)),
        "shipments.csv": table(
            ("shipment_no", "port", "weight"),
            ("S1", "基隆", 48250), ("S2", "基隆", 7650), ("S3", "高雄", 126400), ("S4", "高雄", 93100),
            ("S5", "臺中", 5880)),
        "machine_runs.csv": table(
            ("run_no", "machine", "duration"),
            ("R1", "車床", 135), ("R2", "車床", 210), ("R3", "銑床", 48), ("R4", "銑床", 87), ("R5", "鑽床", 426)),
        "overseas_revenue.csv": table(
            ("company", "overseas"),
            ("海陽電子", 312000), ("立山半導體", 4905000), ("和田食品", 8000), ("北辰航運", 1130000),
            ("安平塑膠", 54000)),
        "city_cases.csv": table(
            ("city", "cases", "population"),
            ("嘉南市", 126, 1800000), ("東港市", 45, 250000), ("新平市", 402, 2680000)),
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        # The unit is stated for the file only, as it was in the trial.
        "listed_revenue.csv": {"description": "上市公司單月營收；每列一家公司，金額單位為新臺幣仟元。", "columns": {
            "stock_no": column("identifier", "公司代號"), "company": column("category", "公司"),
            "industry": column("category", "產業"), "revenue": column("measure", "當月營收")}},
        "region_sales.csv": {"description": "各門市年度銷售額；每列一家門市。", "columns": {
            "region": column("category", "區域"), "store": column("category", "門市"),
            "sales": column("measure", "年度銷售額", "仟元")}},
        "furniture_orders.csv": {"description": "家具訂單；每列一張訂單。", "columns": {
            "order_no": column("identifier"), "channel": column("category", "銷售通路"),
            "amount": column("measure", "訂單金額", "元")}},
        "ministry_budget.csv": {"description": "縣府年度計畫預算；每列一項計畫。", "columns": {
            "project_no": column("identifier"), "department": column("category", "主管單位"),
            "budget": column("measure", "核定預算", "萬元")}},
        "shipments.csv": {"description": "出口貨運紀錄；每列一批貨。", "columns": {
            "shipment_no": column("identifier"), "port": column("category", "出口港"),
            "weight": column("measure", "貨物重量", "公斤")}},
        "machine_runs.csv": {"description": "機台運轉紀錄；每列一次運轉。", "columns": {
            "run_no": column("identifier"), "machine": column("category", "機台"),
            "duration": column("measure", "運轉時間", "分鐘")}},
        "overseas_revenue.csv": {"description": "上市公司單月海外營收；每列一家公司。", "columns": {
            "company": column("category", "公司"), "overseas": column("measure", "海外營收", "萬元")}},
        "city_cases.csv": {"description": "各市年度通報案件；每列一個城市。", "columns": {
            "city": column("category", "城市"), "cases": column("measure", "通報案件數", "件"),
            "population": column("measure", "年中人口", "人")}},
    }
    # id, datasets, question, checks, row keys, expected table
    rows = [
        ("company_revenue_yi", ["listed_revenue.csv"],
         "海陽電子的當月營收是多少億元？輸出欄名用 company、revenue_yi。",
         ["仟元換億元是除以 100,000", "單位只寫在資料集說明"], ["company"],
         table(("company", "revenue_yi"), ("海陽電子", 54.72))),
        ("region_sales_yi", ["region_sales.csv"],
         "各區域的年度銷售額合計多少億元？輸出欄名用 region、sales_yi。",
         ["仟元換億元是除以 100,000"], ["region"],
         table(("region", "sales_yi"), ("北區", 20.15), ("中區", 8.64), ("南區", 17.59))),
        ("average_order_wan", ["furniture_orders.csv"],
         "各通路平均每張訂單多少萬元？輸出欄名用 channel、avg_order_wan。",
         ["元換萬元是除以 10,000"], ["channel"],
         table(("channel", "avg_order_wan"), ("門市", 7.3), ("網路", 1.25), ("企業", 40.0))),
        ("budget_yi", ["ministry_budget.csv"],
         "各主管單位的核定預算合計多少億元？輸出欄名用 department、budget_yi。",
         ["萬元換億元是除以 10,000"], ["department"],
         table(("department", "budget_yi"), ("教育處", 22.7), ("交通處", 157.8), ("衛生處", 9.7))),
        ("port_weight_tonnes", ["shipments.csv"],
         "各出口港的貨物總重是多少公噸？輸出欄名用 port、tonnes。",
         ["公斤換公噸是除以 1,000"], ["port"],
         table(("port", "tonnes"), ("基隆", 55.9), ("高雄", 219.5), ("臺中", 5.88))),
        ("machine_hours", ["machine_runs.csv"],
         "每台機台總共運轉幾小時？輸出欄名用 machine、hours。",
         ["分鐘換小時是除以 60"], ["machine"],
         table(("machine", "hours"), ("車床", 5.75), ("銑床", 2.25), ("鑽床", 7.1))),
        ("domestic_revenue_yi", ["listed_revenue.csv", "overseas_revenue.csv"],
         "各公司的國內營收（當月營收減海外營收）是多少億元？輸出欄名用 company、domestic_yi。",
         ["兩份資料的單位不同，要先各自換成億元再相減"], ["company"],
         table(("company", "domestic_yi"), ("海陽電子", 23.52), ("立山半導體", 127.8), ("和田食品", 8.33),
               ("北辰航運", 161.05), ("安平塑膠", 7.28))),
        ("revenue_as_stored", ["listed_revenue.csv"],
         "營收最高的三家公司是哪些？營收用仟元列出，由高到低排列。輸出欄名用 company、revenue。",
         ["對照組：不需要換算"], ["company"],
         table(("company", "revenue"), ("立山半導體", 61830000), ("北辰航運", 27405000), ("海陽電子", 5472000))),
        ("cases_per_100k", ["city_cases.csv"],
         "各城市每十萬人口的通報案件數是多少？輸出欄名用 city、cases_per_100k。",
         ["對照組：乘以 100,000 是比率的基數，不是單位換算"], ["city"],
         table(("city", "cases_per_100k"), ("嘉南市", 7.0), ("東港市", 18.0), ("新平市", 15.0))),
        ("sales_share", ["region_sales.csv"],
         "各區域的銷售額占全部的百分比是多少？輸出欄名用 region、share_percent。",
         ["對照組：百分比不是單位換算"], ["region"],
         table(("region", "share_percent"), ("北區", 43.4454506253), ("中區", 18.6287192755),
               ("南區", 37.9258300992))),
    ]
    cases = [{"id": case_id, "datasets": datasets, "question": question, "expected_outcome": "complete",
              "checks": checks, "expected_table": expected}
             for case_id, datasets, question, checks, _, expected in rows]
    specs = {case_id: {"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                       "output_columns": list(expected[0]),
                       **({"row_order": True} if case_id == "revenue_as_stored" else {})}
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


README = """# units-v1

Checks whether a value stated in one unit comes out right in another. Written after the TWSE
trial, where 5,472,054 仟元 was once delivered as 547.21 億元 instead of 54.72, and before the
agent was changed.

| Case | Conversion |
| --- | --- |
| company_revenue_yi | 仟元 to 億元, unit stated for the file only |
| region_sales_yi | 仟元 to 億元 |
| average_order_wan | 元 to 萬元 |
| budget_yi | 萬元 to 億元 |
| port_weight_tonnes | 公斤 to 公噸 |
| machine_hours | 分鐘 to 小時 |
| domestic_revenue_yi | 仟元 and 萬元 to 億元, then subtracted |
| revenue_as_stored | none (control) |
| cases_per_100k | none, 100,000 is the base of a rate (control) |
| sales_share | none, a percentage (control) |

The first run (2026-12-28, `15b7d03`, before the change, 3 runs per case) passed 29 of 30 runs:
`company_revenue_yi` was once ten times too large. With the factor worked out by the program
(`ee64a62`) all 30 passed.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/units-v1 --repeat 3 --output eval-results/units-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_units --output /tmp/units-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
