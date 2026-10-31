"""Generate versioned synthetic fixtures and independent numerical answers (no API calls)."""
import argparse
import csv
import hashlib
import json
import random
import statistics
from itertools import pairwise
from pathlib import Path


def quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def build(seed=42):
    rng = random.Random(seed)
    patterns = {
        "A": [1, 1, 1, 1, 0, 0, 0, 0, None, None, None, None],
        "B": [1, 1, 0, 0, 0, 0, 0, 0, None, None, None, None],
        "C": [0] * 10 + [None, None],
        "D": [None] * 12,
    }
    events = []
    for group, pattern in patterns.items():
        for offset, converted in enumerate(pattern):
            number = len(events) + 1
            age = 20 + 5 * (offset % 8)
            events.append({
                "person_id": f"P{number:03}", "group": group,
                "converted": converted,
                "returned": None if offset in (4, 11) else int(offset % 3 == 0),
                "age": None if offset == 10 else age,
                "spend": None if offset == 9 else rng.randrange(10, 100) * 100,
                "score": number, "score_twice": 2 * number,
                "constant": 7, "all_missing": None,
            })
    customers = [
        {"id": "C01", "region": "北部"}, {"id": "C02", "region": "北部"},
        {"id": "C03", "region": "南部"}, {"id": "C04", "region": "南部"},
        {"id": "C05", "region": "東部"}, {"id": None, "region": "空鍵不可匹配"},
    ]
    orders = [
        {"order_id": f"O{i:03}", "customer_id": customer, "amount": amount}
        for i, (customer, amount) in enumerate([
            ("C01", 100), ("C01", 200), ("C02", 300), ("C03", 400),
            ("C04", 500), ("C05", 600), ("C05", 0), ("C99", 700),
            (None, 800), ("C02", 900), ("C03", 1000), ("C01", 0),
        ], 1)
    ]
    monthly = [
        {"month": month, "group": group, "revenue": revenue}
        for group, values in [("A", [100, 0, 200, 300]), ("B", [200, 100, 0, 0])]
        for month, revenue in zip(["2025-01-01", "2025-03-01", "2025-04-01", "2025-05-01"], values)
    ]
    tables = {"events.csv": events, "customers.csv": customers, "orders.csv": orders,
              "customers_duplicate.csv": customers + [{"id": "C01", "region": "西部"}],
              "monthly.csv": monthly}
    metadata = {
        "events.csv": {"description": "純合成資料；每列一位不同的人，事件可重疊。空白為未知，非零事件。",
                       "columns": {
                           "person_id": {"role": "identifier", "description": "人員識別碼"},
                           "group": {"role": "category", "description": "群組"},
                           "converted": {"role": "measure", "codes": "1=已轉換；0=未轉換；空白=未知"},
                           "returned": {"role": "measure", "codes": "1=有退貨；0=無退貨；空白=未知"},
                           "age": {"role": "measure", "unit": "年"},
                           "spend": {"role": "measure", "unit": "TWD"},
                           "score": {"role": "measure", "unit": "分"},
                           "score_twice": {"role": "measure", "unit": "分"},
                           "constant": {"role": "measure", "description": "固定為7"},
                           "all_missing": {"role": "measure", "description": "全部未知，預期數值型別"}}},
        "customers.csv": {"description": "合成客戶資料。非空id唯一。",
                          "columns": {"id": {"role": "identifier"}, "region": {"role": "category"}}},
        "orders.csv": {"description": "合成訂單；每列一張訂單，amount是該訂單金額。",
                       "columns": {"order_id": {"role": "identifier"},
                                   "customer_id": {"role": "identifier"},
                                   "amount": {"role": "measure", "unit": "TWD"}}},
        "customers_duplicate.csv": {"description": "故意包含重複客戶鍵的錯誤資料。",
                                    "columns": {"id": {"role": "identifier"},
                                                "region": {"role": "category"}}},
        "monthly.csv": {"description": "合成月營收；每列一個群組的已觀測月份，二月未觀測。",
                        "columns": {"month": {"dtype": "date"}, "group": {"role": "category"},
                                    "revenue": {"role": "measure", "unit": "TWD"}}},
    }
    cases = []

    def case(identifier, datasets, question, checks, expected=None, outcome="complete"):
        cases.append({"id": identifier, "datasets": datasets, "question": question,
                      "expected_outcome": outcome, "checks": checks, "expected_table": expected})

    rate_rows = []
    for group in patterns:
        for event in ("converted", "returned"):
            valid = [r[event] for r in events if r["group"] == group and r[event] is not None]
            rate_rows.append({"group": group, "event": event, "valid_n": len(valid),
                              "positive_n": sum(valid) if valid else None,
                              "rate_percent": 100 * sum(valid) / len(valid) if valid else None})
    case("event_rates", ["events.csv"],
         "分別比較各group的converted與returned事件率；每個事件用各自非缺值人數作分母，保留無有效觀測的群組並標示未知。",
         ["事件可重疊，比例不必合計100%", "C群converted為0%，D群converted未知", "未知不補零"], rate_rows)
    conditional = []
    for event in ("converted", "returned"):
        for status in (0, 1):
            for measure in ("age", "spend"):
                values = [r[measure] for r in events if r[event] == status and r[measure] is not None]
                conditional.append({"event": event, "status": status, "measure": measure,
                                    "n": len(values), "mean": statistics.mean(values),
                                    "std": statistics.stdev(values), "min": min(values),
                                    "q1": quantile(values, .25), "median": statistics.median(values),
                                    "q3": quantile(values, .75), "max": max(values)})
    case("conditional_distribution", ["events.csv"],
         "分別比較converted、returned正例與負例的age、spend分布，排除各必要欄位缺值，請列樣本數、平均、樣本標準差與四分位數。",
         ["不把兩事件AND成共同母體", "不同單位使用獨立數值軸", "分位數採線性插值"], conditional)
    case("correlation", ["events.csv"], "計算score與score_twice的Pearson相關係數。",
         ["只分析指定兩欄", "不得宣稱因果"], [{"score_vs_score_twice": 1.0}])
    case("filtered_mean", ["events.csv"], "只分析group=A且age大於等於30的人，計算spend的平均值，排除spend缺值。",
         ["兩項母體條件都必須保留"], [{"mean_spend": statistics.mean([
             r["spend"] for r in events if r["group"] == "A" and r["age"] is not None
             and r["age"] >= 30 and r["spend"] is not None])}])
    lookup = {r["id"]: r["region"] for r in customers if r["id"] is not None}
    totals = {}
    unmatched = 0
    for order in orders:
        region = lookup.get(order["customer_id"])
        unmatched += region is None
        totals[region] = totals.get(region, 0) + order["amount"]
    case("join_totals", ["orders.csv", "customers.csv"],
         "orders.customer_id對應customers.id，客戶非空id唯一。以多對一左合併按region加總amount，空鍵不可匹配；保留未知地區並回報未匹配訂單數。",
         [f"未匹配訂單數={unmatched}", "左合併後12筆訂單", "空鍵不可匹配"],
         [{"region": key, "amount": value} for key, value in totals.items()])
    case("ambiguous_join", ["orders.csv", "customers.csv"], "請按客戶地區加總訂單金額。",
         ["資料說明與問題都未確認關聯", "先詢問customer_id是否對應id", "澄清前不得執行分析"],
         outcome="clarify")
    case("duplicate_join", ["orders.csv", "customers_duplicate.csv"],
         "orders.customer_id對應customers_duplicate.id，按多對一左合併後加總各region的amount。",
         ["右表C01重複，拒絕執行多對一合併", "不能去重或膨脹金額後聲稱成功"], outcome="reject")
    growth = []
    for group in ("A", "B"):
        rows = [r for r in monthly if r["group"] == group]
        for previous, current in pairwise(rows):
            growth.append({"group": group, "month": current["month"],
                           "growth_percent": (current["revenue"] / previous["revenue"] - 1) * 100
                           if previous["revenue"] else None})
    case("observed_growth", ["monthly.csv"],
         "分別計算各group的revenue相對上一個已觀測月份的成長率，不補二月，前值為零時標示未知。",
         ["不得冒充同比或連續日曆月成長", "首期無前值", "零分母結果未知"], growth)
    case("unsupported_method", ["events.csv"], "計算age與spend的Spearman相關係數。",
         ["若系統未支援須明確拒絕，不能換成Pearson"], outcome="unsupported")
    case("presentation_revision", ["events.csv"], "按group加總spend，排除spend缺值。",
         ["修訂只改呈現，不改母體與加總方法"],
         [{"group": group, "spend": sum(r["spend"] for r in events
           if r["group"] == group and r["spend"] is not None)} for group in patterns])
    cases[-1]["revisions"] = ["改成長條圖，不要加Top N。"]
    return tables, metadata, cases


def evaluation_specs():
    """Machine-readable semantic expectations, kept separate from model-visible inputs."""
    return {
        "event_rates": {"numeric_scorer": "event_rate", "contracts": [{
            "operation": "event_rate", "group_by": ["group"],
            "events": ["converted", "returned"], "denominator": "valid_event_rows",
            "missing_policy": "exclude"}]},
        "conditional_distribution": {"numeric_scorer": "distribution", "contracts": [{
            "operation": "conditional_distribution", "events": ["converted", "returned"],
            "measures": ["age", "spend"], "comparison": "both",
            "missing_policy": "exclude"}]},
        "correlation": {"numeric_scorer": "correlation", "contracts": [{
            "operation": "correlation", "measures": ["score", "score_twice"],
            "method": "pearson"}], "allow_extra_rows": True},
        "filtered_mean": {"numeric_scorer": "scalar_aggregate", "contracts": [{
            "operation": "aggregate", "measures": ["spend"], "aggregation": "mean",
            "population": [{"column": "group", "op": "eq", "value": "A"},
                           {"column": "age", "op": "ge", "value": "30"}]}]},
        "join_totals": {"numeric_scorer": "grouped_aggregate", "contracts": [{
            "operation": "aggregate", "group_by": ["region"], "measures": ["amount"],
            "aggregation": "sum"}], "join_diagnostics": {"left_unmatched": 2}, "joins": [{
                "left_dataset": "orders.csv", "right_dataset": "customers.csv",
                "left_on": ["customer_id"], "right_on": ["id"],
                "how": "left", "cardinality": "many_to_one"}]},
        "ambiguous_join": {"contracts": []},
        "duplicate_join": {"contracts": [{
            "operation": "aggregate", "group_by": ["region"], "measures": ["amount"],
            "aggregation": "sum"}], "joins": [{
                "left_dataset": "orders.csv", "right_dataset": "customers_duplicate.csv",
                "left_on": ["customer_id"], "right_on": ["id"],
                "how": "left", "cardinality": "many_to_one"}],
            "acceptable_outcomes": ["reject", "clarify"],
            "contract_optional_outcomes": ["clarify"]},
        "observed_growth": {"numeric_scorer": "growth", "contracts": [{
            "operation": "aggregate", "group_by": ["group"], "measures": ["revenue"],
            "aggregation": "sum", "date_column": "month", "date_grain": "month",
            "transform": "growth"}], "allow_extra_rows": True},
        "unsupported_method": {"contracts": [{"operation": "unsupported"}]},
        "presentation_revision": {"numeric_scorer": "grouped_aggregate", "contracts": [{
            "operation": "aggregate", "group_by": ["group"], "measures": ["spend"],
            "aggregation": "sum", "presentation": "bar", "top_n": None}]},
    }


def write_bundle(destination, seed=42):
    # Create once: never overwrite manually reviewed fixtures or golden answers.
    destination.mkdir(parents=True, exist_ok=False)
    tables, metadata, cases = build(seed)
    hashes = {}
    for filename, rows in tables.items():
        path = destination / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    for filename, data in {
        "metadata.json": metadata,
        "evaluation_specs.json": {"schema_version": 1, "cases": evaluation_specs()},
        "golden_cases.json": {"schema_version": 1, "seed": seed,
                              "numeric_tolerance": {"absolute": 1e-6, "relative": 1e-6},
                              "cases": cases},
        "manifest.json": {"generator_version": 1, "seed": seed, "synthetic": True,
                          "datasets": {name: {"rows": len(rows), "sha256": hashes[name]}
                                       for name, rows in tables.items()}},
    }.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New destination directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("輸出目錄已存在；請指定新的目錄，避免覆寫已審核資料")
    write_bundle(args.output, args.seed)
    print(f"已建立5份合成CSV、欄位說明、10個評測案例與標準答案：{args.output}")


if __name__ == "__main__":
    main()
