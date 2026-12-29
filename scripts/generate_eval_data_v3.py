"""Generate the mixed-source synthetic-v3 composable-DAG evaluation bundle."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.generate_eval_data_v2 import build as build_v2

SOURCE_HASHES = {
    "uci_online_retail_ii": "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
    "uci_bike_sharing": "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    "uci_bank_marketing": "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
    "taiwan_finance": "8de5ab397dd9a8d228538db8d204a93b22883cf14a5339c4ccb89754aecc39ee",
    "jcic_sales": "d9d7f92881325090e68bb28983ffc4f67cf7f83deedc86ce0e7d0d4ac581b87b",
    "sec_apple_companyfacts": "73a86c6aedc31f77cac2ea4df5f80f0b3bd7e6eb58bb4e01444fbedf3afb9c43",
}


def _retail_rows():
    values = [
        ("536365", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 6, "2010-12-01 08:26:00", 2.55, 17850, "United Kingdom"),
        ("536365", "71053", "WHITE METAL LANTERN", 6, "2010-12-01 08:26:00", 3.39, 17850, "United Kingdom"),
        ("536365", "84406B", "CREAM CUPID HEARTS COAT HANGER", 8, "2010-12-01 08:26:00", 2.75, 17850, "United Kingdom"),
        ("536365", "84029G", "KNITTED UNION FLAG HOT WATER BOTTLE", 6, "2010-12-01 08:26:00", 3.39, 17850, "United Kingdom"),
        ("C536379", "D", "Discount", -1, "2010-12-01 09:41:00", 27.5, 14527, "United Kingdom"),
        ("C536383", "35004C", "SET OF 3 COLOURED FLYING DUCKS", -1, "2010-12-01 09:49:00", 4.65, 15311, "United Kingdom"),
        ("536414", "22139", None, 56, "2010-12-01 11:52:00", 0.0, None, "United Kingdom"),
        ("536544", "21773", "DECORATIVE ROSE BATHROOM BOTTLE", 1, "2010-12-01 14:32:00", 2.51, None, "United Kingdom"),
        ("536370", "22728", "ALARM CLOCK BAKELIKE PINK", 24, "2010-12-01 08:45:00", 3.75, 12583, "France"),
        ("536370", "22727", "ALARM CLOCK BAKELIKE RED", 24, "2010-12-01 08:45:00", 3.75, 12583, "France"),
        ("536370", "22726", "ALARM CLOCK BAKELIKE GREEN", 12, "2010-12-01 08:45:00", 3.75, 12583, "France"),
        ("536370", "21724", "PANDA AND BUNNIES STICKER SHEET", 12, "2010-12-01 08:45:00", 0.85, 12583, "France"),
        ("C537893", "22450", "SILK PURSE BABUSHKA BLUE", -1, "2010-12-09 10:14:00", 3.35, 12721, "France"),
        ("C537893", "22634", "CHILDS BREAKFAST SET SPACEBOY", -2, "2010-12-09 10:14:00", 9.95, 12721, "France"),
        ("536527", "22809", "SET OF 6 T-LIGHTS SANTA", 6, "2010-12-01 13:04:00", 2.95, 12662, "Germany"),
        ("536527", "84347", "ROTATING SILVER ANGELS T-LIGHT HLDR", 6, "2010-12-01 13:04:00", 2.55, 12662, "Germany"),
        ("536527", "84945", "MULTI COLOUR SILVER T-LIGHT HOLDER", 12, "2010-12-01 13:04:00", 0.85, 12662, "Germany"),
        ("536527", "22242", "5 HOOK HANGER MAGIC TOADSTOOL", 12, "2010-12-01 13:04:00", 1.65, 12662, "Germany"),
        ("C536548", "22244", "3 HOOK HANGER MAGIC GARDEN", -4, "2010-12-01 14:33:00", 1.95, 12472, "Germany"),
        ("C536548", "22242", "5 HOOK HANGER MAGIC TOADSTOOL", -5, "2010-12-01 14:33:00", 1.65, 12472, "Germany"),
    ]
    fields = ("invoice", "stock_code", "description", "quantity", "invoice_date",
              "unit_price", "customer_id", "country")
    customer_ids = sorted({row[6] for row in values if row[6] is not None})
    aliases = {value: f"customer_{index:02}" for index, value in enumerate(customer_ids, 1)}
    rows = [dict(zip(fields, row)) for row in values]
    for row in rows:
        row["customer_id"] = aliases.get(row["customer_id"])
    return rows


def _bike_rows():
    values = [
        ("2011-01-01", 1, 0, 6, 0, 2, .344167, .805833, .160446, 331, 654, 985),
        ("2011-01-02", 1, 0, 0, 0, 2, .363478, .696087, .248539, 131, 670, 801),
        ("2011-01-03", 1, 0, 1, 1, 1, .196364, .437273, .248309, 120, 1229, 1349),
        ("2011-01-31", 1, 0, 1, 1, 2, .180833, .60375, .187192, 42, 1459, 1501),
        ("2011-02-01", 1, 0, 2, 1, 2, .192174, .829565, .053213, 47, 1313, 1360),
        ("2011-02-02", 1, 0, 3, 1, 2, .26, .775417, .264308, 72, 1454, 1526),
        ("2011-03-01", 1, 0, 2, 1, 1, .266667, .535, .216425, 137, 1714, 1851),
        ("2011-03-02", 1, 0, 3, 1, 1, .335, .449583, .307833, 231, 1903, 2134),
        ("2011-03-03", 1, 0, 4, 1, 1, .198333, .318333, .225754, 123, 1562, 1685),
        ("2011-03-31", 2, 0, 4, 1, 3, .268333, .918333, .217646, 179, 1506, 1685),
        ("2011-04-01", 2, 0, 5, 1, 2, .3, .68625, .258708, 307, 1920, 2227),
        ("2011-04-02", 2, 0, 6, 0, 2, .315, .65375, .197146, 898, 1354, 2252),
    ]
    fields = ("dteday", "season", "holiday", "weekday", "workingday", "weathersit",
              "temp", "hum", "windspeed", "casual", "registered", "cnt")
    return [dict(zip(fields, row)) for row in values]


def _bank_rows():
    values = [
        (42, "management", "single", "tertiary", 0, "yes", "yes", "unknown", "yes"),
        (56, "management", "married", "tertiary", 830, "yes", "yes", "unknown", "yes"),
        (58, "management", "married", "tertiary", 2143, "yes", "no", "unknown", "no"),
        (35, "management", "married", "tertiary", 231, "yes", "no", "unknown", "no"),
        (28, "management", "single", "tertiary", 447, "yes", "yes", "unknown", "no"),
        (41, "technician", "married", "secondary", 1270, "yes", "no", "unknown", "yes"),
        (39, "technician", "single", "unknown", 45248, "yes", "no", "unknown", "yes"),
        (44, "technician", "single", "secondary", 29, "yes", "no", "unknown", "no"),
        (43, "technician", "single", "secondary", 593, "yes", "no", "unknown", "no"),
        (53, "technician", "married", "secondary", 6, "yes", "no", "unknown", "no"),
        (45, "blue-collar", "married", "secondary", 154, "yes", "no", "unknown", "yes"),
        (30, "blue-collar", "married", "secondary", 309, "yes", "no", "unknown", "yes"),
        (47, "blue-collar", "married", "unknown", 1506, "yes", "no", "unknown", "no"),
        (57, "blue-collar", "married", "primary", 52, "yes", "no", "unknown", "no"),
        (28, "blue-collar", "married", "secondary", 723, "yes", "yes", "unknown", "no"),
        (59, "admin.", "married", "secondary", 2343, "yes", "no", "unknown", "yes"),
        (56, "admin.", "married", "secondary", 45, "no", "no", "unknown", "yes"),
        (41, "admin.", "divorced", "secondary", 270, "yes", "no", "unknown", "no"),
        (29, "admin.", "single", "secondary", 390, "yes", "no", "unknown", "no"),
        (45, "admin.", "single", "unknown", 13, "yes", "no", "unknown", "no"),
    ]
    fields = ("age", "job", "marital", "education", "balance", "housing", "loan", "contact", "y")
    return [dict(zip(fields, row)) for row in values]


def _taiwan_rows():
    values = [
        ("2025-05", 29.929, 5929.48, 21347.30, 67014),
        ("2025-06", 29.902, 5984.32, 22256.02, 77815),
        ("2025-07", 29.916, 5978.69, 23542.52, 79381),
        ("2025-08", 30.605, 5974.30, 24233.10, 94249),
        ("2025-09", 30.469, 6029.43, 25820.54, 101884),
        ("2025-10", 30.749, 6001.97, 28233.35, 108957),
        ("2025-11", 31.408, 5997.91, 27626.48, 114304),
        ("2025-12", 31.438, 6025.53, 28963.60, 106492),
        ("2026-01", 31.468, 6044.57, 32063.75, 166354),
        ("2026-02", 31.521, 6054.87, 35414.49, 97851),
        ("2026-03", 31.980, 5968.86, 31722.99, 179666),
        ("2026-04", 31.648, 6024.88, 38926.63, 191393),
        ("2026-05", 31.384, 6050.74, 44732.94, 263352),
    ]
    fields = ("月別", "匯率_新台幣兌美元", "外匯存底_億美元", "加權股價指數", "成交值_億元")
    return [dict(zip(fields, row)) for row in values]


def _jcic_rows():
    values = [
        (2012, 0, 10357270592, 37128), (2012, 1, 22102144334, 2061),
        (2013, 0, 8631451221, 31598), (2013, 1, 22056439435, 1982),
        (2014, 0, 7919623167, 27058), (2014, 1, 22962039351, 1962),
        (2015, 0, 6815810287, 27167), (2015, 1, 22079430825, 1988),
        (2016, 0, 7080765501, 27345), (2016, 1, 21052921801, 2038),
        (2017, 0, 7657382261, 27756), (2017, 1, 21960181354, 2030),
        (2018, 0, 8860239924, 27736), (2018, 1, 22951464274, 2062),
        (2019, 0, 8332565955, 27901), (2019, 1, 22414800012, 2028),
        (2020, 0, 7654856081, 27883), (2020, 1, 22650721992, 2048),
        (2021, 0, 7819531590, 21457), (2021, 1, 27122151271, 2143),
        (2022, 0, 8152790382, 19199), (2022, 1, 28765183083, 2180),
        (2023, 0, 7886183524, 22699), (2023, 1, 26267788235, 2250),
        (2024, 0, 8975676903, 22689), (2024, 1, 28137869034, 2306),
    ]
    fields = ("年", "是否公開發行", "營收總和_仟元", "企業家數")
    return [dict(zip(fields, row)) for row in values]


def _sec_rows():
    return [
        {"fiscal_period": "2025Q1", "end_date": "2024-12-28", "revenue_ytd_usd_millions": 124300,
         "inventory_usd_millions": 6911, "accession": "0000320193-25-000008"},
        {"fiscal_period": "2025Q2", "end_date": "2025-03-29", "revenue_ytd_usd_millions": 219659,
         "inventory_usd_millions": 6269, "accession": "0000320193-25-000057"},
        {"fiscal_period": "2025Q3", "end_date": "2025-06-28", "revenue_ytd_usd_millions": 313695,
         "inventory_usd_millions": 5925, "accession": "0000320193-25-000073"},
    ]


def build():
    tables, metadata, cases, specs = build_v2()
    specs["union_region_totals"]["row_order"] = True  # The question asks for rows sorted by region.
    tables.update({
        "uci_online_retail_slice.csv": _retail_rows(),
        "uci_bike_daily_slice.csv": _bike_rows(),
        "uci_bank_marketing_slice.csv": _bank_rows(),
        "taiwan_financial_indicators_slice.csv": _taiwan_rows(),
        "jcic_enterprise_revenue_slice.csv": _jcic_rows(),
        "sec_apple_fiscal_2025_slice.csv": _sec_rows(),
    })
    metadata.update({
        "uci_online_retail_slice.csv": {
            "description": "UCI Online Retail II 2010-2011 工作表的固定交易切片；取消發票以 C 開頭，負數 quantity 表示沖銷。",
            "source_url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
            "license": "CC BY 4.0", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["uci_online_retail_ii"],
            "selection": "英國、法國、德國各取最早四筆一般列與兩筆取消列，另保留兩筆缺 customer_id 的英國列；非空 customer_id 已重編碼。",
            "columns": {"invoice": {"role": "identifier"}, "invoice_date": {"dtype": "date"},
                        "quantity": {"role": "measure", "description": "交易數量；作為單價的無因次乘數，取消列為負數"},
                        "unit_price": {"role": "measure", "unit": "GBP"},
                        "customer_id": {"role": "identifier"}, "country": {"role": "category"}},
        },
        "uci_bike_daily_slice.csv": {
            "description": "UCI Bike Sharing day.csv 的固定日期切片；cnt 應等於 casual + registered。",
            "source_url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
            "license": "CC BY 4.0", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["uci_bike_sharing"],
            "selection": "2011 年 1 至 4 月的 12 個固定日期。",
            "columns": {"dteday": {"dtype": "date"}, "workingday": {"role": "category", "codes": "1=工作日；0=非工作日"},
                        "casual": {"role": "measure", "unit": "次"},
                        "registered": {"role": "measure", "unit": "次"},
                        "cnt": {"role": "measure", "unit": "次"}},
        },
        "uci_bank_marketing_slice.csv": {
            "description": "UCI Bank Marketing bank-full.csv 的固定平衡切片；y=yes 表示客戶申購定期存款。unknown 是原始類別而非空值。",
            "source_url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "license": "CC BY 4.0", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["uci_bank_marketing"],
            "selection": "四種 job 各取最早兩筆 yes 與三筆 no。",
            "columns": {"job": {"role": "category"}, "marital": {"role": "category"},
                        "balance": {"role": "measure", "unit": "EUR"},
                        "contact": {"role": "category", "description": "unknown 是有效原始類別"},
                        "y": {"role": "category", "codes": "yes=申購；no=未申購"}},
        },
        "taiwan_financial_indicators_slice.csv": {
            "description": "政府資料開放平臺每月國內主要金融指標的固定欄位切片，保留中文欄名與跨年度月份。",
            "source_url": "https://data.gov.tw/datasets/30815",
            "license": "政府資料開放授權條款第1版", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["taiwan_finance"],
            "selection": "官方下載檔 2025-05 至 2026-05，選取月別、匯率、外匯存底、指數與成交值。",
            "columns": {"月別": {"role": "category", "description": "YYYY-MM"},
                        "匯率_新台幣兌美元": {"role": "measure", "unit": "TWD/USD"},
                        "外匯存底_億美元": {"role": "measure", "unit": "億美元"},
                        "加權股價指數": {"role": "measure", "unit": "點"},
                        "成交值_億元": {"role": "measure", "unit": "億元"}},
        },
        "jcic_enterprise_revenue_slice.csv": {
            "description": "聯徵中心公開／非公開企業營收與企業家數官方資料；每年依是否公開發行各一列。",
            "source_url": "https://data.gov.tw/dataset/24635",
            "license": "政府資料開放授權條款第1版", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["jcic_sales"],
            "selection": "官方下載檔 2012 至 2024 全部 26 列，移除固定月=12 欄。",
            "columns": {"年": {"role": "category"}, "是否公開發行": {"role": "category", "codes": "1=是；0=否"},
                        "營收總和_仟元": {"role": "measure", "unit": "仟元"},
                        "企業家數": {"role": "measure", "unit": "家"}},
        },
        "sec_apple_fiscal_2025_slice.csv": {
            "description": "SEC Company Facts 中 Apple FY2025 Q1-Q3 的營收累計值與期末存貨；fiscal_period 是公司財年季度。",
            "source_url": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            "license": "SEC public data；遵循 SEC fair access policy", "snapshot_date": "2026-10-28",
            "source_sha256": SOURCE_HASHES["sec_apple_companyfacts"],
            "selection": "RevenueFromContractWithCustomerExcludingAssessedTax 的 FY2025 Q1-Q3 累計 facts，搭配相同期末 InventoryNet；金額縮放為百萬美元。",
            "columns": {"fiscal_period": {"role": "category", "description": "YYYYQn 公司財年季度"},
                        "end_date": {"dtype": "date"},
                        "revenue_ytd_usd_millions": {"role": "measure", "unit": "USD millions"},
                        "inventory_usd_millions": {"role": "measure", "unit": "USD millions"},
                        "accession": {"role": "identifier"}},
        },
    })

    def case(identifier, datasets, question, checks, expected, **evaluation):
        cases.append({"id": identifier, "datasets": datasets, "question": question,
                      "expected_outcome": "complete", "checks": checks,
                      "expected_table": expected})
        specs[identifier] = {"workflow_version": 2, **evaluation}

    retail = tables["uci_online_retail_slice.csv"]
    country_net = defaultdict(float)
    for row in retail:
        country_net[row["country"]] += row["quantity"] * row["unit_price"]
    case("real_retail_country_net_revenue", ["uci_online_retail_slice.csv"],
         "quantity 含取消交易的負數。計算 line_amount=quantity*unit_price，再按 country 加總為 net_revenue_gbp；缺 customer_id 不影響本分析。輸出 country、net_revenue_gbp 的完整 table。",
         ["負數取消交易納入淨額", "不得排除缺customer_id列", "不得把負數取絕對值"],
         [{"country": key, "net_revenue_gbp": value} for key, value in sorted(country_net.items())],
         required_tools=["derive", "aggregate"], output_chart_types=["table"],
         numeric_scorer="records", row_keys=["country"], output_columns=["country", "net_revenue_gbp"])

    cancel = defaultdict(int)
    counts = defaultdict(int)
    for row in retail:
        counts[row["country"]] += 1
        cancel[row["country"]] += int(row["invoice"].startswith("C"))
    case("real_retail_cancellation_rate", ["uci_online_retail_slice.csv"],
         "invoice 以 C 開頭代表取消列。按 country 計算 cancelled_rows、row_count 與 cancellation_percent=cancelled_rows/row_count*100；缺 customer_id 仍計入列數。輸出完整 table。",
         ["以invoice文字判斷取消", "分母為原始列數", "缺customer_id仍計入"],
         [{"country": key, "cancelled_rows": cancel[key], "row_count": counts[key],
           "cancellation_percent": cancel[key] / counts[key] * 100} for key in sorted(counts)],
         required_tools=["derive", "aggregate"], output_chart_types=["table"],
         numeric_scorer="records", row_keys=["country"],
         output_columns=["country", "cancelled_rows", "row_count", "cancellation_percent"])

    bike = tables["uci_bike_daily_slice.csv"]
    working = defaultdict(list)
    for row in bike:
        working[row["workingday"]].append(row["cnt"])
    case("real_bike_workingday_mean", ["uci_bike_daily_slice.csv"],
         "先 derive cnt_delta=cnt-casual-registered，再 assert cnt_delta 範圍為[0,0]，接著按 workingday 計算 cnt 的 mean 與 row_count。輸出 workingday、mean_cnt、row_count 的 table。",
         ["先核對總數公式", "工作日與非工作日分組", "mean忽略缺值"],
         [{"workingday": key, "mean_cnt": sum(values) / len(values), "row_count": len(values)}
          for key, values in sorted(working.items())],
         required_tools=["derive", "assert", "aggregate"], output_chart_types=["table"],
         numeric_scorer="records", row_keys=["workingday"],
         output_columns=["workingday", "mean_cnt", "row_count"])

    month_totals = defaultdict(int)
    for row in bike:
        month_totals[row["dteday"][:7] + "-01"] += row["cnt"]
    bike_growth = []
    prior = None
    for month, total in sorted(month_totals.items()):
        bike_growth.append({"month": month, "total_cnt": total,
                            "growth_percent": None if prior is None else (total / prior - 1) * 100})
        prior = total
    case("real_bike_monthly_growth", ["uci_bike_daily_slice.csv"],
         "將 dteday 依月分桶，按月加總 cnt，再按連續月份計算 growth_percent；先依月份排序。輸出折線圖與 month、total_cnt、growth_percent 的完整 table。",
         ["日期分桶", "連續月份window", "首月成長率為空"], bike_growth,
         required_tools=["date", "aggregate", "window"], output_chart_types=["line", "table"],
         numeric_scorer="records", month_columns=["month"], row_keys=["month"], row_order=True,
         output_columns=["month", "total_cnt", "growth_percent"])

    bank = tables["uci_bank_marketing_slice.csv"]
    job_rows = defaultdict(list)
    for row in bank:
        job_rows[row["job"]].append(row["y"])
    case("real_bank_job_subscription_rate", ["uci_bank_marketing_slice.csv"],
         "y=yes 表示申購。按 job 計算 subscribed_rows、row_count 與 subscription_percent=subscribed_rows/row_count*100；contact=unknown 是有效類別，不是缺值。輸出完整 table。",
         ["yes/no轉事件", "unknown不可當缺值", "分母為每個job全部列"],
         [{"job": key, "subscribed_rows": values.count("yes"), "row_count": len(values),
           "subscription_percent": values.count("yes") / len(values) * 100}
          for key, values in sorted(job_rows.items())],
         required_tools=["derive", "aggregate"], output_chart_types=["table"],
         numeric_scorer="records", row_keys=["job"],
         output_columns=["job", "subscribed_rows", "row_count", "subscription_percent"])

    indicators = tables["taiwan_financial_indicators_slice.csv"]
    exchange_growth = []
    prior = None
    for row in indicators:
        rate = row["匯率_新台幣兌美元"]
        exchange_growth.append({"月別": row["月別"], "匯率_新台幣兌美元": rate,
                                "匯率月增率_percent": None if prior is None else (rate / prior - 1) * 100})
        prior = rate
    case("real_taiwan_exchange_growth", ["taiwan_financial_indicators_slice.csv"],
         "月別是 YYYY-MM。轉成日期並排序後，計算連續月份匯率_新台幣兌美元的月增率百分比；跨年度仍須連續。輸出折線圖與欄名固定為月別、匯率_新台幣兌美元、匯率月增率_percent的table。",
         ["中文欄名", "YYYY-MM型別轉換", "跨年度連續月份"], exchange_growth,
         required_tools=["cast", "window"], output_chart_types=["line", "table"],
         numeric_scorer="records", month_columns=["月別"], row_keys=["月別"], row_order=True,
         output_columns=["月別", "匯率_新台幣兌美元", "匯率月增率_percent"])

    latest = [row for row in tables["jcic_enterprise_revenue_slice.csv"] if row["年"] == 2024]
    grand = sum(row["營收總和_仟元"] for row in latest)
    case("real_jcic_2024_revenue_share", ["jcic_enterprise_revenue_slice.csv"],
         "只取年=2024，計算公開與非公開企業的營收總和_仟元及全體營收 grand_total，再 broadcast 總計並計算 revenue_share_percent。輸出是否公開發行、營收總和_仟元、企業家數、grand_total、revenue_share_percent。",
         ["明確篩選2024", "總計只算一次", "中文欄位與二元分類"],
         [{**row, "grand_total": grand, "revenue_share_percent": row["營收總和_仟元"] / grand * 100}
          for row in latest],
         required_tools=["filter", "aggregate", "broadcast", "derive"],
         output_chart_types=["table"], numeric_scorer="records", row_keys=["是否公開發行"],
         output_columns=["是否公開發行", "營收總和_仟元", "企業家數", "grand_total", "revenue_share_percent"])

    sec = tables["sec_apple_fiscal_2025_slice.csv"]
    sec_expected = []
    prior_ytd = None
    for row in sec:
        quarterly = row["revenue_ytd_usd_millions"] if prior_ytd is None else row["revenue_ytd_usd_millions"] - prior_ytd
        sec_expected.append({"fiscal_period": row["fiscal_period"],
                             "quarterly_revenue_usd_millions": quarterly,
                             "inventory_usd_millions": row["inventory_usd_millions"]})
        prior_ytd = row["revenue_ytd_usd_millions"]
    case("real_sec_apple_ytd_to_quarter", ["sec_apple_fiscal_2025_slice.csv"],
         "fiscal_period 是 Apple 公司財年 YYYYQn，end_date 是實際季末日期，revenue_ytd_usd_millions 自財年 Q1 累計。依 end_date 排序並檢查連續季度，將它還原為 quarterly_revenue_usd_millions；fiscal_period=2025Q1 保留原值。輸出 fiscal_period、quarterly_revenue_usd_millions、inventory_usd_millions 的完整 table。",
         ["以實際end_date排序", "Q1保留累計", "Q2/Q3以累計差額還原"], sec_expected,
         required_tools=["window", "derive"], output_chart_types=["table"],
         numeric_scorer="records", row_keys=["fiscal_period"], row_order=True,
         output_columns=["fiscal_period", "quarterly_revenue_usd_millions", "inventory_usd_millions"])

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
        "manifest.json": {"generator_version": 3, "synthetic": False, "snapshot_date": "2026-10-28",
            "source_archives": SOURCE_HASHES,
            "datasets": {name: {"rows": len(rows), "sha256": hashes[name]} for name, rows in tables.items()}},
    }
    for filename, data in payloads.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# synthetic-v3

這是一套混合資料評測包：沿用 synthetic-v2 的 8 個精確邊界案例，另加入 8 個由公開真實資料
建立的固定小型切片，共 16 個 `workflow_version=2` DAG 案例。切片不含姓名、地址或直接個資。

真實來源涵蓋 UCI Online Retail II、UCI Bike Sharing、UCI Bank Marketing、台灣政府每月金融指標、
聯徵中心企業營收，以及 SEC Apple Company Facts。各資料的來源、授權、選取規則、下載日期與原始
檔 SHA-256 記錄於 `metadata.json` 與 `manifest.json`。

Kaggle competition 資料通常需要登入並同意競賽條款，因此不直接提交。未來可在確認授權後，另以
Store Sales 或 M5 的固定切片擴充大型多表壓力測試。

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --list
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 \
  --output eval-results/synthetic-v3
```

重新產生至新目錄：

```bash
uv run python -m scripts.generate_eval_data_v3 --output /tmp/synthetic-v3-check
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("輸出目錄已存在；請指定新目錄，避免覆寫已審核資料")
    write_bundle(args.output)
    print(f"已建立15份CSV與16個DAG評測案例：{args.output}")


if __name__ == "__main__":
    main()
