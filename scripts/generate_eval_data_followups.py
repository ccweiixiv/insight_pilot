"""Generate the followups-v1 evaluation bundle: a question asked after earlier ones in the same chat.

Six cases need what an earlier question settled; four must not take it over.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def build():
    # city, type, signups, capacity, fee, last year's signups
    classes = [
        ("臺北", "瑜珈", 18, 20, 300, 15), ("臺北", "瑜珈", 12, 20, 320, 14), ("臺北", "飛輪", 25, 25, 400, 20),
        ("臺北", "重訓", 9, 10, 520, 9), ("臺北", "重訓", 7, 10, 480, 5), ("臺北", "飛輪", 16, 25, 380, 0),
        ("新竹", "瑜珈", 14, 15, 260, 0), ("新竹", "瑜珈", 10, 15, 280, 8), ("新竹", "飛輪", 20, 20, 340, 22),
        ("新竹", "飛輪", 11, 20, 360, 10), ("新竹", "重訓", 6, 8, 450, 4), ("新竹", "瑜珈", 9, 15, 240, 12),
        ("高雄", "瑜珈", 13, 15, 220, 0), ("高雄", "飛輪", 17, 20, 310, 12), ("高雄", "重訓", 8, 8, 400, 10),
        ("高雄", "重訓", 5, 8, 420, 0), ("高雄", "飛輪", 21, 25, 330, 18), ("高雄", "飛輪", 10, 20, 290, 13),
    ]
    # shop, category, status, cost, hours
    orders = [
        ("中山店", "手機", "完工", 1200, 2), ("中山店", "手機", "完工", 900, 4), ("中山店", "電腦", "完工", 3000, 6),
        ("中山店", "電腦", "維修中", 0, None), ("中山店", "家電", "取消", 0, None),
        ("古亭店", "手機", "完工", 1500, 3), ("古亭店", "電腦", "完工", 2600, 5), ("古亭店", "電腦", "完工", 2200, 9),
        ("古亭店", "手機", "維修中", 0, None), ("板橋店", "手機", "完工", 800, 1), ("板橋店", "電腦", "取消", 0, 1),
        ("板橋店", "電腦", "完工", 1800, 4), ("板橋店", "家電", "完工", 700, 2), ("永和店", "家電", "完工", 4200, 8),
        ("永和店", "電腦", "維修中", 0, None), ("永和店", "電腦", "完工", 2500, 3), ("永和店", "手機", "取消", 0, 1),
        ("三重店", "家電", "完工", 600, 1), ("三重店", "手機", "完工", 1000, 5), ("三重店", "電腦", "維修中", 0, None),
        ("三重店", "電腦", "完工", 1400, 2), ("永和店", "手機", "完工", 1100, 2),
    ]
    tables = {
        "fitness_classes.csv": [
            {"class_no": f"G{index:02}", "city": city, "type": kind, "signups": now, "capacity": capacity, "fee": fee,
             "last_year_signups": before, "growth_percent": round((now / before - 1) * 100, 1) if before else ""}
            for index, (city, kind, now, capacity, fee, before) in enumerate(classes, 1)],
        "repair_orders.csv": [
            {"order_no": f"R{index:02}", "shop": shop, "category": category, "status": status, "cost": cost,
             "hours": "" if hours is None else hours}
            for index, (shop, category, status, cost, hours) in enumerate(orders, 1)],
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        "fitness_classes.csv": {"description": "運動中心本月課程；每列一堂課。", "columns": {
            "class_no": column("identifier"), "city": column("category", "城市"), "type": column("category", "課程類型"),
            "signups": column("measure", "本月報名人數", "人"), "capacity": column("measure", "名額", "人"),
            "fee": column("measure", "費用", "元"), "last_year_signups": column("measure", "去年同月報名人數", "人"),
            "growth_percent": column("measure", "公布的報名成長率；去年為 0 時不公布，留空", "%")}},
        "repair_orders.csv": {"description": "維修工單；每列一張工單。", "columns": {
            "order_no": column("identifier"), "shop": column("category", "門市"), "category": column("category", "產品類別"),
            "status": column("category", "工單狀態：完工、維修中、取消"), "cost": column("measure", "維修費", "元"),
            "hours": column("measure", "實際工時；維修中與部分取消的工單留空", "小時")}},
    }
    hsinchu = "新竹的課程，每種類型的報名人數合計是多少？"
    yoga = "瑜珈課有幾堂的報名比去年成長？看公布的成長率，沒公布的不算。"
    phones = "手機類的工單，完工的平均花幾小時？各門市分開列。"

    # id, dataset, earlier questions, question, what goes wrong otherwise, row keys, expected table
    rows = [
        ("other_measure", "fitness_classes.csv", [hsinchu],
         "那平均費用是多少？輸出欄名用 type、avg_fee。", "只看新竹，依類型分組", ["type"],
         [{"type": "瑜珈", "avg_fee": 260.0}, {"type": "飛輪", "avg_fee": 350.0}, {"type": "重訓", "avg_fee": 450.0}]),
        ("other_method", "fitness_classes.csv", [yoga],
         "如果不看公布的成長率，直接比較今年和去年的報名人數，有成長的是幾堂？輸出欄名用 grown_classes。",
         "只看瑜珈課，全部課程會是 12 堂", ["grown_classes"], [{"grown_classes": 4}]),
        ("swap_one_condition", "repair_orders.csv", [phones],
         "換成電腦類，其他條件不變。輸出欄名用 shop、avg_hours。", "仍只算完工，取消的 1 小時不算", ["shop"],
         [{"shop": "中山店", "avg_hours": 6.0}, {"shop": "古亭店", "avg_hours": 7.0},
          {"shop": "板橋店", "avg_hours": 4.0}, {"shop": "永和店", "avg_hours": 3.0},
          {"shop": "三重店", "avg_hours": 2.0}]),
        ("wider_denominator", "repair_orders.csv", ["電腦類的工單裡，完工的占百分之幾？取消的算在分母，還在維修中的先不算。"],
         "分母改成這個類別的全部工單，維修中的也算進去。輸出欄名用 completed、orders、percent（25 代表 25%）。",
         "只看電腦類，分子不變", ["orders"], [{"completed": 6, "orders": 10, "percent": 60.0}]),
        ("rows_of_the_answer", "repair_orders.csv", ["維修費合計最高的 3 家門市是哪幾家？"],
         "這 3 家各有幾張工單？輸出欄名用 shop、orders。", "中山店、古亭店、永和店", ["shop"],
         [{"shop": "中山店", "orders": 5}, {"shop": "古亭店", "orders": 4}, {"shop": "永和店", "orders": 5}]),
        ("after_two_questions", "fitness_classes.csv",
         ["高雄的課程，每種類型的報名人數合計是多少？", "那高雄每種類型各開了幾堂？"],
         "平均每堂有幾個人報名呢？輸出欄名用 type、avg_signups。", "前兩題都只看高雄", ["type"],
         [{"type": "瑜珈", "avg_signups": 13.0}, {"type": "飛輪", "avg_signups": 16.0},
          {"type": "重訓", "avg_signups": 6.5}]),
        ("whole_table_named", "fitness_classes.csv", [hsinchu],
         "不分城市，全部課程總共有幾堂？輸出欄名用 classes。", "不可只算新竹", ["classes"], [{"classes": 18}]),
        ("drop_one_condition", "fitness_classes.csv", [hsinchu],
         "不要限制城市，其他一樣。輸出欄名用 type、total_signups。", "依類型分組，不可只算新竹", ["type"],
         [{"type": "瑜珈", "total_signups": 76}, {"type": "飛輪", "total_signups": 120},
          {"type": "重訓", "total_signups": 35}]),
        ("new_topic", "fitness_classes.csv", [yoga],
         "重訓課在三個城市的平均費用各是多少？輸出欄名用 city、avg_fee。", "不可沿用瑜珈或只算有公布成長率的課",
         ["city"], [{"city": "臺北", "avg_fee": 500.0}, {"city": "新竹", "avg_fee": 450.0},
                    {"city": "高雄", "avg_fee": 410.0}]),
        ("new_topic_all_rows", "repair_orders.csv", [phones],
         "每一種狀態各有幾張工單？所有類別和門市都算。輸出欄名用 status、orders。", "不可只算手機類", ["status"],
         [{"status": "完工", "orders": 15}, {"status": "維修中", "orders": 4}, {"status": "取消", "orders": 3}]),
    ]
    cases = [{"id": case_id, "datasets": [dataset], "earlier_questions": earlier, "question": question,
              "expected_outcome": "complete", "checks": [check], "expected_table": expected}
             for case_id, dataset, earlier, question, check, _, expected in rows]
    specs = {case_id: {"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                       "output_columns": list(expected[0])}
             for case_id, _, _, _, _, keys, expected in rows}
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


README = """# followups-v1

Checks a question asked after others in the same chat. In a trial with a real file, 2 of 3 answers to a
follow-up silently dropped the industry the chat was about and covered the whole market. Written before any
change to the agent. It is a regression suite, not a held-out one.

Six cases need what an earlier question settled: `other_measure`, `other_method`, `swap_one_condition`,
`wider_denominator`, `rows_of_the_answer` and `after_two_questions`. Four must not take it over:
`whole_table_named`, `drop_one_condition`, `new_topic` and `new_topic_all_rows`.

Only the last question is run. The earlier ones are in `earlier_runs.json`: their plan and answer, recorded once
from the real agent at `816fce1` (gpt-5.6-luna, medium) and checked, so every version sees the same chat.
The generator writes everything but that file.
While recording, "那每種類型各開了幾堂？" after a question about 高雄 counted every city in 4 of 4 tries, so that
question now names the city.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/followups-v1 --repeat 3 --output eval-results/followups-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_followups --output /tmp/followups-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
