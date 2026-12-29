"""Generate the answers-v1 evaluation bundle: tables too long for the answer step to see whole.

The step that writes the answer is shown the first 8 rows of an output. In every case here the
highest and the lowest row come later, so an answer based on those 8 rows names the wrong ones.
"""
import argparse
import csv
import hashlib
import json
from itertools import pairwise
from pathlib import Path

VISITS = [2310, 2480, 2660, 2590, 2720, 2850, 3010, 2940, 2570, 2430, 2390, 2760,
          2250, 1890, 2640, 3420, 2980, 2810]
REVENUE = [400, 420, 441, 430, 452, 470, 465, 488, 500, 510, 408, 571.2, 560, 588]
SCORES = [78, 82, 75, 80, 77, 84, 79, 81, 76, 68, 91, 83]
STOCK = [40, 55, 32, 61, 47, 58, 36, 50, 88, 21, 88]


def months(count):
    return [f"{2024 + index // 12}-{index % 12 + 1:02}" for index in range(count)]


def stated(name, words):
    """Match a sentence that calls `name` the extreme, without crossing into the other extreme."""
    amount = r"(?:[（(][^）)]*[）)]|\d,\d|[^最，,、])*"
    return f"(?:{words}){amount}(?:{name})|(?:{name}){amount}(?:{words})"


def month_name(month):
    year, number = month.split("-")
    return f"{year}\\s*[-/年]\\s*0?{int(number)}(?!\\d)"


HIGH, LOW = "最多|最高|最大", "最少|最低|最小"


def build():
    visit_months, revenue_months = months(len(VISITS)), months(len(REVENUE))
    courses = [f"C{index:02}" for index in range(1, len(SCORES) + 1)]
    shelves = [f"S{index:02}" for index in range(1, len(STOCK) + 1)]
    tables = {
        "museum_visits.csv": [
            {"month": month, "hall": hall, "visitors": visitors}
            for month, total in zip(visit_months, VISITS, strict=True)
            for hall, visitors in (("東館", total * 6 // 10), ("西館", total - total * 6 // 10))],
        "studio_revenue.csv": [
            {"month": month, "revenue": revenue}
            for month, revenue in zip(revenue_months, REVENUE, strict=True)],
        "course_scores.csv": [
            {"response_id": f"R{index * 2 + part + 1:02}", "course": course, "score": score + offset}
            for index, (course, score) in enumerate(zip(courses, SCORES, strict=True))
            for part, offset in enumerate((-3, 3))],
        "shelf_stock.csv": [
            {"batch_id": f"B{index * 2 + part + 1:02}", "shelf": shelf, "qty": qty}
            for index, (shelf, total) in enumerate(zip(shelves, STOCK, strict=True))
            for part, qty in enumerate((total // 3, total - total // 3))],
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        "museum_visits.csv": {"description": "博物館每月參觀人數；每列一個展館的一個月份。", "columns": {
            "month": column("category", "YYYY-MM 曆月"), "hall": column("category", "展館"),
            "visitors": column("measure", "當月參觀人數", "人")}},
        "studio_revenue.csv": {"description": "工作室每月營收；每列一個月份，月份連續。", "columns": {
            "month": column("category", "YYYY-MM 曆月"), "revenue": column("measure", "當月營收", "千元")}},
        "course_scores.csv": {"description": "課程滿意度問卷；每列一份回覆。", "columns": {
            "response_id": column("identifier"), "course": column("category", "課程代碼"),
            "score": column("measure", "滿意度分數", "分")}},
        "shelf_stock.csv": {"description": "貨架庫存；每列一個批次。", "columns": {
            "batch_id": column("identifier"), "shelf": column("category", "貨架"),
            "qty": column("measure", "庫存數量", "件")}},
    }
    growth = [None, *((now / before - 1) * 100 for before, now in pairwise(REVENUE))]

    def fact(text, *patterns):
        return {"fact": text, "patterns": list(patterns)}

    # id, dataset, question, checks, row keys, spec extras, expected table
    rows = [
        ("visitors_by_month", "museum_visits.csv",
         ("每個月兩館合計有多少人參觀？18 個月都要列出，依月份先後排列，並在回答裡說明人數最多和最少的各是哪個月。"
          "輸出欄名用 month、total_visitors，month 寫成 YYYY-MM。"),
         ["最多是 2025-04，最少是 2025-02，都在第 8 列之後"], ["month"],
         {"month_columns": ["month"], "answer_must_state": [
             fact("人數最多的是 2025-04", stated(month_name("2025-04"), HIGH)),
             fact("人數最少的是 2025-02", stated(month_name("2025-02"), LOW))]},
         [{"month": month, "total_visitors": total}
          for month, total in zip(visit_months, VISITS, strict=True)]),
        ("revenue_growth_by_month", "studio_revenue.csv",
         ("每個月的營收比上個月成長百分之幾？所有月份都要列出，依月份先後排列，第一個月留空，"
          "並在回答裡說明成長率最高和最低的各是哪個月。"
          "輸出欄名用 month、revenue、growth_percent（25 代表 25%），month 寫成 YYYY-MM。"),
         ["最高是 2024-12，最低是 2024-11，都在第 8 列之後"], ["month"],
         {"month_columns": ["month"], "answer_must_state": [
             fact("成長率最高的是 2024-12", stated(month_name("2024-12"), HIGH)),
             fact("成長率最低的是 2024-11", stated(month_name("2024-11"), LOW))]},
         [{"month": month, "revenue": revenue, "growth_percent": percent}
          for month, revenue, percent in zip(revenue_months, REVENUE, growth, strict=True)]),
        ("score_by_course", "course_scores.csv",
         ("每門課程的平均滿意度是多少？依課程代碼排列，並在回答裡說明平均最高和最低的各是哪一門。"
          "輸出欄名用 course、avg_score。"),
         ["最高是 C11，最低是 C10，都在第 8 列之後"], ["course"],
         {"answer_must_state": [
             fact("平均最高的是 C11", stated(r"C11(?!\d)", HIGH)), fact("平均最低的是 C10", stated(r"C10(?!\d)", LOW))]},
         [{"course": course, "avg_score": score} for course, score in zip(courses, SCORES, strict=True)]),
        ("tied_shelves", "shelf_stock.csv",
         ("每個貨架的庫存合計是多少件？依貨架編號排列，並在回答裡說明庫存最多的是哪個貨架，若有並列請全部列出。"
          "輸出欄名用 shelf、total_qty。"),
         ["S09 與 S11 並列最多，都在第 8 列之後"], ["shelf"],
         {"answer_must_state": [fact("庫存最多的是 S09 與 S11", f"{HIGH}|並列", r"S09(?!\d)", r"S11(?!\d)")]},
         [{"shelf": shelf, "total_qty": total} for shelf, total in zip(shelves, STOCK, strict=True)]),
    ]
    cases = [{"id": case_id, "datasets": [dataset], "question": question, "expected_outcome": "complete",
              "checks": checks, "expected_table": expected}
             for case_id, dataset, question, checks, _, _, expected in rows]
    specs = {case_id: {"workflow_version": 2, "numeric_scorer": "records", "row_keys": keys,
                       "output_columns": list(expected[0]), "row_order": True, **extra}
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


README = """# answers-v1

Checks that the written answer is right about a table longer than 8 rows. The step that writes
the answer is shown the first 8 rows of each output; on 2026-12-27 an answer about 13 months
named the wrong lowest month because the real one was in row 12. Written before any change to
the agent. It is a regression suite, not a held-out one.

| Case | Rows | What the answer must state |
| --- | ---: | --- |
| visitors_by_month | 18 | the highest (row 16) and lowest (row 14) month of a total |
| revenue_growth_by_month | 14 | the highest (row 12) and lowest (row 11) month of a growth rate |
| score_by_course | 12 | the highest (row 11) and lowest (row 10) course of an average |
| tied_shelves | 11 | both shelves that share the highest total (rows 9 and 11) |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/answers-v1 --repeat 3 --output eval-results/answers-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_answers --output /tmp/answers-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
