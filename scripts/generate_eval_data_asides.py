"""Generate the asides-v1 evaluation bundle: a table with fixed columns plus one number in the text.

The number is not a column the user asked for, so a plan has to compute it beside the table.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def stated(number, unit):
    grouped = f"{number:,}"
    digits = grouped if grouped == str(number) else f"(?:{number}|{grouped})"
    # Either with its unit, or right after a word such as "total" without one.
    return (rf"(?<![\d.,]){digits}(?:\.0+)?\s*(?:{unit})"
            rf"|(?:共|為|是|計|：|:|=)\s*{digits}(?:\.0+)?(?![\d.,]*[\d%])")


def build():
    tables = {
        "library_fines.csv": [
            {"fine_id": f"F{index:02}", "branch": branch, "status": status, "amount": amount}
            for index, (branch, status, amount) in enumerate([
                ("東區", "已繳", 60), ("東區", "已繳", 45), ("東區", "免除", 80), ("東區", "已繳", 30),
                ("南區", "已繳", 120), ("南區", "免除", 25), ("南區", "已繳", 90), ("西區", "已繳", 15),
                ("西區", "免除", 70), ("西區", "已繳", 55), ("西區", "已繳", 40), ("北區", "已繳", 75),
            ], 1)],
        "parcels.csv": [
            {"parcel_id": f"P{index:02}", "zone": zone, "result": result, "days": days}
            for index, (zone, result, days) in enumerate([
                ("A區", "送達", 2), ("A區", "送達", 4), ("A區", "遺失", 30), ("A區", "送達", 3),
                ("B區", "送達", 5), ("B區", "退回", 12), ("B區", "送達", 7), ("B區", "遺失", 30),
                ("C區", "送達", 1), ("C區", "送達", 2), ("C區", "退回", 9), ("C區", "送達", 3),
                ("C區", "送達", 2), ("C區", "遺失", 30), ("C區", "退回", 14), ("B區", "退回", 11),
            ], 1)],
        "event_signups.csv": [
            {"signup_no": index, "event": event, "member_id": member}
            for index, (event, member) in enumerate([
                ("路跑", "M01"), ("路跑", "M02"), ("路跑", "M01"), ("路跑", "M03"), ("路跑", "M04"),
                ("路跑", "M04"), ("路跑", "M04"), ("攝影", "M01"), ("攝影", "M05"), ("攝影", "M05"),
                ("烘焙", "M02"), ("烘焙", "M06"), ("烘焙", "M07"), ("烘焙", "M07"),
            ], 1)],
        "work_hours.csv": [
            {"entry_id": f"W{index:02}", "staff_id": staff, "hours": hours}
            for index, (staff, hours) in enumerate([
                ("S1", 8), ("S1", 6), ("S2", 7), ("S3", 9), ("S3", 5), ("S4", 4), ("S9", 11),
                ("S2", 3), ("S8", 6),
            ], 1)],
        "staff.csv": [{"staff_id": staff, "team": team}
                      for staff, team in (("S1", "設計"), ("S2", "設計"), ("S3", "工程"), ("S4", "客服"))],
    }

    def column(role, description="", unit=""):
        return {"role": role, **({"description": description} if description else {}),
                **({"unit": unit} if unit else {})}

    metadata = {
        "library_fines.csv": {"description": "圖書館逾期罰金；每列一筆罰金。", "columns": {
            "fine_id": column("identifier"), "branch": column("category", "分館"),
            "status": column("category", "處理結果：已繳、免除"), "amount": column("measure", "罰金金額", "元")}},
        "parcels.csv": {"description": "包裹配送紀錄；每列一件包裹。", "columns": {
            "parcel_id": column("identifier"), "zone": column("category", "配送區"),
            "result": column("category", "配送結果：送達、退回、遺失"),
            "days": column("measure", "從寄出到結案的天數", "天")}},
        "event_signups.csv": {"description": "活動報名紀錄；每列一次送出表單，同一人可能重複送出。", "columns": {
            "signup_no": column("identifier"), "event": column("category", "活動"),
            "member_id": column("identifier", "會員編號")}},
        "work_hours.csv": {"description": "工時紀錄；每列一筆。", "columns": {
            "entry_id": column("identifier"), "staff_id": column("identifier", "員工編號"),
            "hours": column("measure", "工時", "小時")}},
        "staff.csv": {"description": "員工名單；每列一位員工。", "columns": {
            "staff_id": column("identifier", "員工編號"), "team": column("category", "所屬團隊")}},
    }

    def fact(text, number, unit):
        return {"answer_must_state": [{"fact": text, "patterns": [stated(number, unit)]}]}

    # id, datasets, question, checks, row keys, fact, expected table
    rows = [
        ("fines_collected", ["library_fines.csv"],
         ("各分館實際收到的罰金合計多少元？免除的不算，並在回答裡說明免除的罰金一共是多少元。"
          "輸出欄名用 branch、collected。"),
         ["免除金額是加總，不是筆數"], ["branch"], fact("免除的罰金一共 175 元", 175, "元"),
         [{"branch": "東區", "collected": 135}, {"branch": "南區", "collected": 210},
          {"branch": "西區", "collected": 110}, {"branch": "北區", "collected": 75}]),
        ("delivery_days_by_zone", ["parcels.csv"],
         ("各配送區的包裹平均幾天送達？只算有送達的，退回和遺失的不算，並在回答裡說明一共有幾件沒有算進去。"
          "輸出欄名用 zone、delivered、avg_days。"),
         ["退回與遺失都要計入未採計件數"], ["zone"], fact("一共有 7 件沒有算進去", 7, "件|筆|個"),
         [{"zone": "A區", "delivered": 3, "avg_days": 3.0}, {"zone": "B區", "delivered": 2, "avg_days": 6.0},
          {"zone": "C區", "delivered": 4, "avg_days": 2.0}]),
        ("members_per_event", ["event_signups.csv"],
         ("每個活動有幾位會員報名？同一位會員在同一個活動重複送出表單只算一次，並在回答裡說明一共扣掉幾筆重複的報名。"
          "輸出欄名用 event、members。"),
         ["跨活動的同一會員不是重複"], ["event"], fact("一共扣掉 5 筆重複報名", 5, "筆|次|個|張|份"),
         [{"event": "路跑", "members": 4}, {"event": "攝影", "members": 2}, {"event": "烘焙", "members": 3}]),
        ("hours_by_team", ["work_hours.csv", "staff.csv"],
         ("work_hours 的 staff_id 對應 staff 的 staff_id。各團隊的工時合計是幾小時？"
          "在員工名單裡找不到的人不算進任何團隊，並在回答裡說明這些沒算進去的工時一共幾小時。"
          "輸出欄名用 team、total_hours。"),
         ["未匹配的是工時合計，不是筆數"], ["team"], fact("沒算進去的工時一共 17 小時", 17, "(?:個)?小時"),
         [{"team": "設計", "total_hours": 24}, {"team": "工程", "total_hours": 14},
          {"team": "客服", "total_hours": 4}]),
    ]
    cases = [{"id": case_id, "datasets": datasets, "question": question, "expected_outcome": "complete",
              "checks": checks, "expected_table": expected}
             for case_id, datasets, question, checks, _, _, expected in rows]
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


README = """# asides-v1

Checks questions that fix the columns of the table and also want one number in the text, such
as how many rows were left out. In the full run at `be0a3db`, 3 of 4 failures were such
questions: the plan either computed the number in a step nothing used, added it to the table
as an extra column, or left it out, and each was rejected in turn. Written before any change to
the agent. It is a regression suite, not a held-out one.

| Case | What the answer must state |
| --- | --- |
| fines_collected | the sum of the amounts left out |
| delivery_days_by_zone | the count of rows left out, over two statuses |
| members_per_event | the count of duplicates removed |
| hours_by_team | the hours of staff missing from the second table |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/asides-v1 --repeat 3 --output eval-results/asides-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_asides --output /tmp/asides-v1
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
