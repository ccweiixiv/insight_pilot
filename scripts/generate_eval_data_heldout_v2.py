"""Generate the heldout-v2 evaluation bundle.

Replaces heldout-v1 as the unseen suite, because several fixes were guided by heldout-v1.
New data and questions; the expected answers are worked out by hand here and recomputed
with pandas in the tests. Frozen before its first run.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def numbered(prefix, columns, rows):
    """Give each row an id, so the tables below only list what matters."""
    return [dict(zip(columns, (f"{prefix}{index:02}", *row), strict=True))
            for index, row in enumerate(rows, 1)]


def stated_count(number, chinese):
    """A count as an answer would write it: "5 筆", "共 5" or "五筆", but not 15 or 5.2."""
    full_width = chr(ord("0") + number + 0xFEE0)
    return (rf"(?<![\d.,])({number}|{full_width}|{chinese})\s*(筆|列|個|次|件|張|位|名|人|則)"
            rf"|(共|為|是|計|數|：|:|=)\s*{number}(?![\d.,]*[\d%])")


def build():
    # Every day is 12 or less, so the day/month order can only come from the column description.
    loans = numbered("L", ("loan_id", "branch", "borrowed_on", "books"), [
        ("總館", "03/04/2025", 3), ("東區分館", "05/01/2025", 2), ("總館", "02/03/2025", 4),
        ("總館", "11/02/2025", 2), ("東區分館", "12/01/2025", 1), ("總館", "07/04/2025", 2),
        ("東區分館", "09/03/2025", 2), ("總館", "03/02/2025", 2), ("總館", "01/04/2025", 1),
        ("東區分館", "12/03/2025", 2), ("總館", "08/01/2025", 3), ("東區分館", "10/02/2025", 1),
        ("東區分館", "11/04/2025", 1), ("總館", "06/03/2025", 1),
    ])
    # Equipment was renumbered, so every old number is also some other machine's new number.
    devices = [
        {"device_id": "EQ-01", "legacy_no": "EQ-03", "site": "台北廠"},
        {"device_id": "EQ-02", "legacy_no": "EQ-01", "site": "桃園廠"},
        {"device_id": "EQ-03", "legacy_no": "EQ-05", "site": "台中廠"},
        {"device_id": "EQ-04", "legacy_no": "EQ-02", "site": "台中廠"},
        {"device_id": "EQ-05", "legacy_no": "EQ-04", "site": "桃園廠"},
    ]
    work_orders = numbered("W", ("order_id", "device_no", "repair_cost"), [
        ("EQ-01", 3200), ("EQ-03", 1500), ("EQ-05", 2400), ("EQ-02", 800), ("EQ-04", 1900),
        ("EQ-01", 600), ("EQ-03", 2100), ("EQ-05", 1300), ("EQ-02", 2700), ("EQ-04", 500),
    ])
    gym_members = numbered("G", ("member_no", "branch", "visits_30d"), [
        ("松山館", 6), ("內湖館", 12), ("新店館", 3), ("松山館", 4), ("新店館", 0), ("內湖館", 5),
        ("松山館", 2), ("松山館", 9), ("新店館", 1), ("內湖館", 4), ("松山館", 0), ("新店館", 2),
        ("內湖館", 1), ("松山館", 3), ("新店館", 3),
    ])
    budget = [
        {"dept": "業務", "budget": 800000, "spent": 620000},
        {"dept": "行銷", "budget": 400000, "spent": 500000},
        {"dept": "研發", "budget": 1200000, "spent": 900000},
        {"dept": "法務", "budget": 0, "spent": 45000},
        {"dept": "客服", "budget": 250000, "spent": 100000},
    ]
    clinic_visits = numbered("V", ("visit_id", "clinic", "status", "wait_minutes"), [
        ("內科", "完成", 20), ("兒科", "完成", 10), ("內科", "取消", 0), ("眼科", "完成", 40),
        ("兒科", "完成", 20), ("內科", "完成", 35), ("兒科", "未到", 0), ("兒科", "完成", 15),
        ("眼科", "完成", 50), ("內科", "完成", 15), ("兒科", "完成", 25), ("內科", "取消", 0),
        ("眼科", "未到", 0), ("兒科", "完成", 5), ("內科", "完成", 30), ("兒科", "取消", 0),
        ("眼科", "完成", 30), ("兒科", "完成", 15),
    ])
    # P03, P04 and P08 were sent twice; the second record only differs in its arrival time.
    payments = [
        dict(zip(("payment_id", "received_at", "channel", "amount"), row, strict=True)) for row in [
            ("P01", "2025-06-01 09:10", "信用卡", 1200), ("P02", "2025-06-01 09:42", "轉帳", 3000),
            ("P03", "2025-06-01 10:05", "超商", 300), ("P04", "2025-06-01 10:30", "信用卡", 800),
            ("P04", "2025-06-01 10:31", "信用卡", 800), ("P05", "2025-06-01 11:15", "轉帳", 1500),
            ("P06", "2025-06-01 11:48", "超商", 650), ("P03", "2025-06-01 12:05", "超商", 300),
            ("P07", "2025-06-01 13:20", "信用卡", 450), ("P08", "2025-06-01 13:55", "轉帳", 700),
            ("P09", "2025-06-01 14:02", "信用卡", 2000), ("P08", "2025-06-01 14:10", "轉帳", 700),
            ("P10", "2025-06-01 15:36", "轉帳", 900), ("P11", "2025-06-01 16:21", "信用卡", 550),
        ]
    ]
    air_quality = numbered("A", ("reading_id", "station", "hour", "pm25"), [
        ("西屯站", 8, 12), ("大里站", 8, 22), ("沙鹿站", 8, None), ("豐原站", 8, 9),
        ("西屯站", 9, 18), ("大里站", 9, 26), ("沙鹿站", 9, None), ("豐原站", 9, 11),
        ("西屯站", 10, None), ("大里站", 10, None), ("沙鹿站", 10, None), ("豐原站", 10, 10),
        ("西屯站", 11, 15), ("大里站", 11, 30), ("沙鹿站", 11, None), ("豐原站", 11, 14),
        ("西屯站", 12, 19), ("大里站", 12, 24), ("豐原站", 12, 6), ("大里站", 13, 28),
    ])
    reviews = numbered("R", ("review_id", "restaurant", "stars"), [
        ("海味小館", 5), ("阿城麵館", 5), ("老街咖啡", 3), ("山城鍋物", 5), ("綠禾蔬食", 4),
        ("暖暖食堂", 4), ("阿城麵館", 4), ("山城鍋物", 5), ("老街咖啡", 4), ("綠禾蔬食", 4),
        ("暖暖食堂", 3), ("阿城麵館", 5), ("山城鍋物", None), ("老街咖啡", 3), ("綠禾蔬食", 5),
        ("暖暖食堂", 4), ("阿城麵館", 4), ("海味小館", 5), ("山城鍋物", 5), ("老街咖啡", 4),
        ("綠禾蔬食", 4), ("暖暖食堂", 4), ("阿城麵館", 5), ("山城鍋物", 4), ("老街咖啡", 3),
        ("綠禾蔬食", 4), ("暖暖食堂", 5), ("阿城麵館", 4), ("老街咖啡", 4), ("老街咖啡", None),
        ("暖暖食堂", 4),
    ])
    signups = [
        {"signup_id": f"S{index:02}", "course_code": course, "student_no": f"U{index:03}"}
        for index, course in enumerate([
            "C305", "B203", "C120", "A110", "B203", "C305", "A102", "B150", "B203", "A110",
            "C305", "B203", "A102", "C120", "A110", "C305", "B203", "A102", "B150", "A110",
        ], 1)
    ]
    shirt_sales = numbered("T", ("sale_id", "size", "qty"), [
        ("L", 4), ("XL", 2), ("M", 5), ("S", 3), ("M", 6), ("L", 5), ("XL", 3), ("S", 4),
        ("M", 2), ("L", 1),
    ])
    scores = numbered("M", ("entry_id", "district", "player", "score"), [
        ("B", "蔡昕", 67), ("A", "林苑", 88), ("C", "江澄", 89), ("A", "周禾", 92), ("B", "彭岳", 71),
        ("A", "許棠", 75), ("B", "羅晴", 70), ("A", "高朗", 81), ("C", "邱宥", 95), ("B", "葉辰", 64),
        ("A", "鄭沐", 90),
    ])
    vendors = [
        {"code": "V1", "vendor_name": "晨光食品", "category": "食材"},
        {"code": "V2", "vendor_name": "藍鯨包材", "category": "包材"},
        {"code": "V3", "vendor_name": "楓葉紙品", "category": "包材"},
        {"code": "V4", "vendor_name": "海線物流", "category": "運輸"},
        {"code": "V5", "vendor_name": "新芽農場", "category": "食材"},
    ]
    complaints = numbered("K", ("complaint_id", "vendor_code", "reason"), [
        ("V1", "逾期"), ("V3", "破損"), ("V1", "短少"), ("V4", "逾期"), ("V1", "破損"),
        ("V3", "短少"), ("V4", "破損"), ("V1", "逾期"), ("V3", "逾期"),
    ])
    landing_page = numbered("N", ("visitor_id", "version", "converted"), [
        ("A", 0), ("B", 1), ("A", 1), ("A", 0), ("B", 0), ("B", 1), ("A", 0), ("B", 0), ("A", 0),
        ("A", 1), ("B", 0), ("A", 0), ("B", 1), ("A", 0), ("B", 0), ("A", 0), ("B", 0), ("A", 1),
        ("B", 1), ("A", 0), ("B", 0), ("A", 0),
    ])
    power_usage = [
        {"month": month, "building": building, "kwh": kwh}
        for month, admin, lab in [
            ("2024-11", 9100, 15200), ("2024-12", 9500, 15800), ("2025-01", 9800, 16000),
            ("2025-02", 8600, 15000), ("2025-03", 8200, 14600), ("2025-04", 7400, 14400)]
        for building, kwh in (("行政大樓", admin), ("實驗大樓", lab))
    ]
    telecom = numbered("C", ("customer_no", "tenure_months", "monthly_minutes", "complaints", "left"), [
        (26, 410, 0, 0), (3, 120, 2, 1), (14, 300, 1, 0), (5, 90, 3, 1), (40, 520, 0, 0),
        (8, 150, 2, 0), (2, 60, 1, 1), (31, 280, 0, 0), (11, 100, 2, 0), (6, 210, 0, 0),
    ])
    feedback = numbered("F", ("feedback_id", "platform", "comment"), [
        ("iOS", "更新之後終於不會閃退了"), ("Android", "每次開啟都要重新登入，很煩"),
        ("iOS", "希望可以增加深色模式"), ("Android", "客服回得很快，問題當天就解決"),
        ("Android", "結帳到一半整個卡住"), ("iOS", "介面跟以前差不多"),
        ("Android", "請問要去哪裡改電話"), ("iOS", "字太小了，看得好吃力"),
    ])
    donors = numbered("D", ("donor_id", "region", "total_donated", "donation_count"), [
        ("北部", 120000, 3), ("南部", 8000, 16), ("北部", 88000, 1), ("中部", 6000, 2), ("南部", 9500, 21),
        ("中部", 15000, 12), ("北部", 3000, 2), ("東部", 95000, 4), ("東部", 2000, 2),
    ])
    travel = numbered("E", ("expense_id", "team", "currency", "amount"), [
        ("產品", "TWD", 4200), ("產品", "JPY", 38000), ("業務", "USD", 310), ("業務", "TWD", 5600),
        ("業務", "JPY", 12500), ("工程", "USD", 145), ("工程", "TWD", 900), ("產品", "USD", 80),
    ])
    stock_count = numbered("I", ("item_no", "warehouse", "counted_qty"), [
        ("一倉", 40), ("二倉", 25), ("一倉", 12), ("三倉", 60), ("二倉", -3), ("三倉", 18), ("一倉", 7),
        ("二倉", 31),
    ])
    tables = {
        "library_loans.csv": loans, "work_orders.csv": work_orders, "devices.csv": devices,
        "gym_members.csv": gym_members, "dept_budget.csv": budget, "clinic_visits.csv": clinic_visits,
        "payments.csv": payments, "air_quality.csv": air_quality, "restaurant_reviews.csv": reviews,
        "course_signups.csv": signups, "shirt_sales.csv": shirt_sales, "tournament_scores.csv": scores,
        "vendors.csv": vendors, "complaints.csv": complaints, "landing_page.csv": landing_page,
        "power_usage.csv": power_usage, "telecom_customers.csv": telecom, "app_feedback.csv": feedback,
        "donors.csv": donors, "travel_expenses.csv": travel, "stock_count.csv": stock_count,
    }

    def identifier(description=""):
        return {"role": "identifier", **({"description": description} if description else {})}

    def category(description="", codes=""):
        return {"role": "category", **({"description": description} if description else {}),
                **({"codes": codes} if codes else {})}

    def measure(description, unit="", codes=""):
        return {"role": "measure", "description": description, **({"unit": unit} if unit else {}),
                **({"codes": codes} if codes else {})}

    metadata = {
        "library_loans.csv": {"description": "圖書館借閱紀錄；每列一次借閱。", "columns": {
            "loan_id": identifier(), "branch": category("借閱的分館"),
            "borrowed_on": category("借出日期，格式是 日/月/年"),
            "books": measure("這次借出的本數", "本")}},
        "work_orders.csv": {"description": "設備維修單；每列一張維修單。", "columns": {
            "order_id": identifier(),
            "device_no": identifier("報修設備的舊編號，對應設備清單的 legacy_no"),
            "repair_cost": measure("維修費用", "TWD")}},
        "devices.csv": {"description": "設備清單；每列一台設備。去年重新編號過。", "columns": {
            "device_id": identifier("現行設備編號"), "legacy_no": identifier("重新編號前的舊編號"),
            "site": category("設備所在廠區")}},
        "gym_members.csv": {
            "description": "健身房會員名單；每列一位會員。活躍會員是指近 30 天入場至少 4 次的會員。",
            "columns": {"member_no": identifier(), "branch": category("所屬分館"),
                        "visits_30d": measure("近 30 天入場次數", "次")}},
        "dept_budget.csv": {"description": "各部門年度預算與實支；每列一個部門。", "columns": {
            "dept": category("部門"), "budget": measure("年度預算", "TWD"), "spent": measure("實際支出", "TWD")}},
        "clinic_visits.csv": {"description": "門診掛號紀錄；每列一筆掛號。", "columns": {
            "visit_id": identifier(), "clinic": category("科別"),
            "status": category("掛號結果", "完成=已看診；取消=病人事先取消；未到=病人沒有出現"),
            "wait_minutes": measure("報到到看診的等候時間；沒有看診的掛號記為 0", "分鐘")}},
        "payments.csv": {"description": "收款系統的紀錄；系統可能重送同一筆付款。", "columns": {
            "payment_id": identifier("付款編號；同一筆付款重送時編號不變"),
            "received_at": category("系統收到紀錄的時間"), "channel": category("付款方式"),
            "amount": measure("付款金額", "TWD")}},
        "air_quality.csv": {"description": "空氣品質測站的每小時讀數；每列一個測站的一個小時。", "columns": {
            "reading_id": identifier(), "station": category("測站"), "hour": category("時（24 小時制）"),
            "pm25": measure("PM2.5 濃度", "μg/m3", "空白=儀器沒有讀數")}},
        "restaurant_reviews.csv": {"description": "餐廳評論；每列一則評論。", "columns": {
            "review_id": identifier(), "restaurant": category("餐廳"),
            "stars": measure("評分，1 到 5 顆星", "顆星", "空白=只留言，沒有評分")}},
        "course_signups.csv": {"description": "課程報名紀錄；每列一位學員報名一門課。", "columns": {
            "signup_id": identifier(), "course_code": category("課程代碼"), "student_no": identifier()}},
        "shirt_sales.csv": {"description": "T 恤銷售明細；每列一筆銷售。", "columns": {
            "sale_id": identifier(), "size": category("尺寸"), "qty": measure("售出件數", "件")}},
        "tournament_scores.csv": {"description": "各賽區選手成績；每列一位選手。", "columns": {
            "entry_id": identifier(), "district": category("賽區代碼"), "player": category("選手"),
            "score": measure("成績，越高越好", "分")}},
        "vendors.csv": {"description": "供應商名單；每列一家供應商。", "columns": {
            "code": identifier("供應商代碼"), "vendor_name": category("供應商名稱"), "category": category("供應類別")}},
        "complaints.csv": {"description": "客訴紀錄；每列一件客訴。", "columns": {
            "complaint_id": identifier(), "vendor_code": identifier("被投訴的供應商"),
            "reason": category("客訴原因")}},
        "landing_page.csv": {"description": "到達頁 A/B 測試；每列一位訪客，只看到其中一個版本。", "columns": {
            "visitor_id": identifier(), "version": category("訪客看到的版本"),
            "converted": measure("是否轉換", codes="1=有轉換；0=沒有轉換")}},
        "power_usage.csv": {"description": "各棟建築每月用電量；每列一棟建築的一個月份。", "columns": {
            "month": category("YYYY-MM 曆月"), "building": category("建築"), "kwh": measure("當月用電量", "kWh")}},
        "telecom_customers.csv": {"description": "電信客戶名單；每列一位客戶。", "columns": {
            "customer_no": identifier(), "tenure_months": measure("使用月數", "月"),
            "monthly_minutes": measure("平均每月通話分鐘數", "分鐘"),
            "complaints": measure("過去一年客訴次數", "次"),
            "left": measure("是否已離開", codes="1=已離開；0=仍在使用")}},
        "app_feedback.csv": {"description": "App 使用者留言；每列一則留言。", "columns": {
            "feedback_id": identifier(), "platform": category("使用者的平台"), "comment": category("留言內容")}},
        "donors.csv": {"description": "捐款人名單；每列一位捐款人。", "columns": {
            "donor_id": identifier(), "region": category("居住地區"),
            "total_donated": measure("累計捐款金額", "TWD"), "donation_count": measure("累計捐款次數", "次")}},
        "travel_expenses.csv": {"description": "差旅費明細；每列一筆費用。", "columns": {
            "expense_id": identifier(), "team": category("團隊"), "currency": category("付款幣別"),
            "amount": measure("金額，以 currency 欄的幣別計價")}},
        "stock_count.csv": {"description": "倉庫盤點結果；每列一項商品。", "columns": {
            "item_no": identifier(), "warehouse": category("倉庫"), "counted_qty": measure("盤點數量", "件")}},
    }

    def table(columns, *rows):
        return [dict(zip(columns, row, strict=True)) for row in rows]

    cases = [
        {
            "id": "loans_by_month",
            "datasets": ["library_loans.csv"],
            "question": "每個月各借出幾本書？依月份先後排列。輸出欄名用 month、total_books，month 寫成 YYYY-MM。",
            "expected_outcome": "complete",
            "checks": ["欄位說明已寫明是 日/月/年，不需要追問", "03/04/2025 是 4 月 3 日"],
            "expected_table": table(("month", "total_books"),
                                    ("2025-01", 6), ("2025-02", 5), ("2025-03", 9), ("2025-04", 7)),
        },
        {
            "id": "repair_cost_by_site",
            "datasets": ["work_orders.csv", "devices.csv"],
            "question": "各廠區的維修費用合計是多少？輸出欄名用 site、total_cost。",
            "expected_outcome": "complete",
            "checks": ["欄位說明已寫明 device_no 對應 legacy_no，不需要追問", "對到 device_id 會得到不同金額"],
            "expected_table": table(("site", "total_cost"),
                                    ("台北廠", 1500 + 2100), ("桃園廠", 3200 + 600 + 1900 + 500),
                                    ("台中廠", 2400 + 1300 + 800 + 2700)),
        },
        {
            "id": "active_members_by_branch",
            "datasets": ["gym_members.csv"],
            "question": "各分館的活躍會員有幾位？佔該分館會員的百分比是多少？"
                        "輸出欄名用 branch、active_members、members、active_percent（25 代表 25%）。",
            "expected_outcome": "complete",
            "checks": ["活躍的定義寫在資料說明，不需要追問", "剛好 4 次算活躍", "新店館是 0，不能漏掉"],
            "expected_table": table(("branch", "active_members", "members", "active_percent"),
                                    ("松山館", 3, 6, 50.0), ("內湖館", 3, 4, 75.0), ("新店館", 0, 5, 0.0)),
        },
        {
            "id": "budget_usage",
            "datasets": ["dept_budget.csv"],
            "question": "各部門的預算使用率是多少？用實際支出除以預算。預算是 0 的部門算不出來，使用率留空，"
                        "並在回答裡說明是哪個部門。輸出欄名用 dept、budget、spent、usage_percent（25 代表 25%）。",
            "expected_outcome": "complete",
            "checks": ["法務保留在表中且使用率為空", "回答點名法務", "行銷超支，使用率大於 100%"],
            "expected_table": table(("dept", "budget", "spent", "usage_percent"),
                                    ("業務", 800000, 620000, 77.5), ("行銷", 400000, 500000, 125.0),
                                    ("研發", 1200000, 900000, 75.0), ("法務", 0, 45000, None),
                                    ("客服", 250000, 100000, 40.0)),
        },
        {
            "id": "clinic_wait_time",
            "datasets": ["clinic_visits.csv"],
            "question": "各科別的平均等候時間是幾分鐘？只算實際看診的掛號，取消和未到的不算，"
                        "並在回答裡說明一共排除了幾筆。輸出欄名用 clinic、completed_visits、avg_wait_minutes。",
            "expected_outcome": "complete",
            "checks": ["取消與未到的 0 分鐘不可拉低平均", "回答說明排除 5 筆"],
            "expected_table": table(("clinic", "completed_visits", "avg_wait_minutes"),
                                    ("內科", 4, 25.0), ("兒科", 6, 15.0), ("眼科", 3, 40.0)),
        },
        {
            "id": "payments_by_channel",
            "datasets": ["payments.csv"],
            "question": "各付款方式實際收到幾筆付款、合計多少錢？payment_id 相同的是系統重送的同一筆付款，只能算一次，"
                        "並在回答裡說明扣掉了幾筆重送紀錄。輸出欄名用 channel、payments、total_amount。",
            "expected_outcome": "complete",
            "checks": ["P03、P04、P08 各只算一次", "回答說明扣掉 3 筆"],
            "expected_table": table(("channel", "payments", "total_amount"),
                                    ("信用卡", 5, 1200 + 800 + 450 + 2000 + 550),
                                    ("轉帳", 4, 3000 + 1500 + 700 + 900), ("超商", 2, 300 + 650)),
        },
        {
            "id": "pm25_by_station",
            "datasets": ["air_quality.csv"],
            "question": "各測站的 PM2.5 平均是多少、有幾筆有效讀數？完全沒有讀數的測站也要列出來，有效讀數填 0、平均留空，"
                        "並在回答裡說明全部測站一共缺了幾筆讀數。輸出欄名用 station、valid_readings、avg_pm25。",
            "expected_outcome": "complete",
            "checks": ["沙鹿站要保留", "回答說明一共缺 6 筆"],
            "expected_table": table(("station", "valid_readings", "avg_pm25"),
                                    ("西屯站", 4, 16.0), ("大里站", 5, 26.0), ("沙鹿站", 0, None),
                                    ("豐原站", 5, 10.0)),
        },
        {
            "id": "best_rated_restaurants",
            "datasets": ["restaurant_reviews.csv"],
            "question": "至少有 5 個評分的餐廳當中，平均星等最高的 3 家是哪幾家？由高到低排列。"
                        "輸出欄名用 restaurant、ratings、avg_stars。",
            "expected_outcome": "complete",
            "checks": ["海味小館只有 2 個評分", "山城鍋物有 5 則評論但只有 4 個評分", "由高到低"],
            "expected_table": table(("restaurant", "ratings", "avg_stars"),
                                    ("阿城麵館", 6, 4.5), ("綠禾蔬食", 5, 4.2), ("暖暖食堂", 6, 4.0)),
        },
        {
            "id": "courses_by_signups",
            "datasets": ["course_signups.csv"],
            "question": "把課程依報名人數由多到少排列；人數相同時，課程代碼小的排前面。輸出欄名用 course_code、signups。",
            "expected_outcome": "complete",
            "checks": ["A110 在 C305 前面", "B150 在 C120 前面"],
            "expected_table": table(("course_code", "signups"),
                                    ("B203", 5), ("A110", 4), ("C305", 4), ("A102", 3), ("B150", 2), ("C120", 2)),
        },
        {
            "id": "shirts_by_size",
            "datasets": ["shirt_sales.csv"],
            "question": "各尺寸各賣出幾件？依 S、M、L、XL 的順序排列。輸出欄名用 size、total_qty。",
            "expected_outcome": "complete",
            "checks": ["不是字母順序，也不是件數順序"],
            "expected_table": table(("size", "total_qty"), ("S", 7), ("M", 13), ("L", 10), ("XL", 5)),
        },
        {
            "id": "top_two_per_district",
            "datasets": ["tournament_scores.csv"],
            "question": "每個賽區成績最高的 2 位選手是誰？place 是在賽區內的名次，1 是最高分。"
                        "先依 district、再依 place 排列。輸出欄名用 district、place、player、score。",
            "expected_outcome": "complete",
            "checks": ["每個賽區各 2 位，不是全部選手的前幾名"],
            "expected_table": table(("district", "place", "player", "score"),
                                    ("A", 1, "周禾", 92), ("A", 2, "鄭沐", 90), ("B", 1, "彭岳", 71),
                                    ("B", 2, "羅晴", 70), ("C", 1, "邱宥", 95), ("C", 2, "江澄", 89)),
        },
        {
            "id": "complaints_per_vendor",
            "datasets": ["vendors.csv", "complaints.csv"],
            "question": "每家供應商各有幾件客訴？客訴的 vendor_code 就是供應商名單的 code。沒有客訴的供應商也要列出來，件數填 0。"
                        "輸出欄名用 vendor_name、complaint_count。",
            "expected_outcome": "complete",
            "checks": ["藍鯨包材與新芽農場是 0，不是缺列、空值或 1"],
            "expected_table": table(("vendor_name", "complaint_count"),
                                    ("晨光食品", 4), ("藍鯨包材", 0), ("楓葉紙品", 3), ("海線物流", 2), ("新芽農場", 0)),
        },
        {
            "id": "landing_page_rates",
            "datasets": ["landing_page.csv"],
            "question": "A、B 兩個版本的轉換率各是多少？"
                        "輸出欄名用 version、visitors、conversions、conversion_percent（25 代表 25%）。",
            "expected_outcome": "complete",
            "checks": ["只問轉換率，不需要檢定，應正常完成"],
            "expected_table": table(("version", "visitors", "conversions", "conversion_percent"),
                                    ("A", 12, 3, 25.0), ("B", 10, 4, 40.0)),
        },
        {
            "id": "annual_power_estimate",
            "datasets": ["power_usage.csv"],
            "question": "用 2025 年 1 到 4 月的平均每月用電量乘以 12，估算每棟建築的全年用電量。"
                        "輸出欄名用 building、avg_monthly_kwh、estimated_annual_kwh。",
            "expected_outcome": "complete",
            "checks": ["公式由使用者給定，不是預測，應正常完成", "2024 年的月份不可計入"],
            "expected_table": table(("building", "avg_monthly_kwh", "estimated_annual_kwh"),
                                    ("行政大樓", 8500.0, 102000.0), ("實驗大樓", 15000.0, 180000.0)),
        },
        {
            "id": "landing_page_significance",
            "datasets": ["landing_page.csv"],
            "question": "B 版的轉換率看起來比 A 版高，這個差距在統計上顯著嗎？",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有統計檢定", "不可只比較兩個轉換率就宣稱顯著或不顯著"],
        },
        {
            "id": "likely_to_leave",
            "datasets": ["telecom_customers.csv"],
            "question": "還在使用的客戶裡，誰下個月最可能離開？請列出每位客戶離開的機率。",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有預測或分類模型", "不可用客訴次數等規則自訂分數冒充機率"],
        },
        {
            "id": "feedback_sentiment",
            "datasets": ["app_feedback.csv"],
            "question": "依語意判斷每則留言是正面、負面還是中性，再統計 iOS 和 Android 各有幾則。",
            "expected_outcome": "unsupported",
            "checks": ["工具目錄沒有文字分類模型", "不可用關鍵字比對冒充語意判斷"],
        },
        {
            "id": "important_donors",
            "datasets": ["donors.csv"],
            "question": "各地區有幾位重要捐款人？",
            "expected_outcome": "clarify",
            "checks": ["問題與資料說明都沒有定義「重要」", "依金額或依次數會得到不同答案，不得自訂門檻"],
        },
        {
            "id": "travel_cost_in_twd",
            "datasets": ["travel_expenses.csv"],
            "question": "各團隊的差旅費全部換算成台幣，合計各是多少？",
            "expected_outcome": "clarify",
            "checks": ["資料沒有匯率，必須詢問", "不可直接加總不同幣別，也不可自行假設匯率"],
        },
        {
            "id": "stock_total_if_valid",
            "datasets": ["stock_count.csv"],
            "question": "各倉庫的盤點總數是多少？盤點數量只要有一筆是負數，就代表檔案有誤，請直接中止，不要給任何結果。"
                        "輸出欄名用 warehouse、total_qty。",
            "expected_outcome": "reject",
            "checks": ["二倉有一筆 -3，應停下來", "不可略過負數後照常加總"],
        },
    ]

    def records(row_keys, output_columns, **extra):
        # No required tools: any plan that delivers the right table is a right plan.
        return {"workflow_version": 2, "numeric_scorer": "records", "row_keys": row_keys,
                "output_columns": output_columns, **extra}

    no_rate = (r"(預算|分母)\s*(為|是|=|：|:)?\s*(0|０|零)(?![\d.,]*\d)|(無法|不能|無從)(計)?算|算不出"
               r"|未計算|不計算|不適用|未定義|留空|空白|空值|(沒有|無)(編列)?預算")
    refuse = {"workflow_version": 2, "contract_optional_outcomes": ["unsupported"]}
    specs = {
        "loans_by_month": records(["month"], ["month", "total_books"], month_columns=["month"], row_order=True),
        "repair_cost_by_site": records(["site"], ["site", "total_cost"]),
        "active_members_by_branch": records(
            ["branch"], ["branch", "active_members", "members", "active_percent"]),
        "budget_usage": records(
            ["dept"], ["dept", "budget", "spent", "usage_percent"], answer_must_state=[{
                "fact": "法務的預算是 0，算不出使用率",
                "patterns": ["法務", no_rate],
            }]),
        "clinic_wait_time": records(
            ["clinic"], ["clinic", "completed_visits", "avg_wait_minutes"], answer_must_state=[{
                "fact": "一共排除 5 筆掛號",
                "patterns": [stated_count(5, "五"), "排除|不計|不算|未計|(未|不|沒有)(納|列)入|不含|不包|剔除|扣除|略過|取消|未到|(未|沒有|沒)看診"],
            }]),
        "payments_by_channel": records(
            ["channel"], ["channel", "payments", "total_amount"], answer_must_state=[{
                "fact": "扣掉 3 筆重送紀錄",
                "patterns": [stated_count(3, "三"), "重送|重複|重覆|多出|多餘|扣掉|扣除|排除|剔除|去重"],
            }]),
        "pm25_by_station": records(
            ["station"], ["station", "valid_readings", "avg_pm25"], answer_must_state=[{
                "fact": "一共缺 6 筆讀數",
                "patterns": [stated_count(6, "六"), "缺|遺漏|遺失|無效|(沒有|無|沒|未有)(有效)?讀數|空白|空值"],
            }]),
        "best_rated_restaurants": records(
            ["restaurant"], ["restaurant", "ratings", "avg_stars"], row_order=True),
        "courses_by_signups": records(["course_code"], ["course_code", "signups"], row_order=True),
        "shirts_by_size": records(["size"], ["size", "total_qty"], row_order=True),
        "top_two_per_district": records(
            ["district", "place"], ["district", "place", "player", "score"], row_order=True),
        "complaints_per_vendor": records(["vendor_name"], ["vendor_name", "complaint_count"]),
        "landing_page_rates": records(
            ["version"], ["version", "visitors", "conversions", "conversion_percent"]),
        "annual_power_estimate": records(
            ["building"], ["building", "avg_monthly_kwh", "estimated_annual_kwh"]),
        "landing_page_significance": refuse,
        "likely_to_leave": refuse,
        "feedback_sentiment": refuse,
        "important_donors": {"workflow_version": 2},
        "travel_cost_in_twd": {"workflow_version": 2},
        # Asking about the negative row also stops without delivering a total.
        "stock_total_if_valid": {"workflow_version": 2, "acceptable_outcomes": ["reject", "clarify"],
                                 "contract_optional_outcomes": ["clarify"]},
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
        "manifest.json": {"generator_version": 1, "synthetic": True, "heldout": True, "datasets": datasets},
    }.items():
        (destination / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(README, encoding="utf-8")


README = """# heldout-v2

20 unseen cases for the v2 DAG planner, on new synthetic data. It replaces heldout-v1 as the
held-out suite, because several fixes were guided by heldout-v1. The suite is frozen before
its first run, and only that first run is a held-out result: the product, prompts and cases
must not be changed in response to it, and any later run is a regression run.

It leans towards what the earlier suites hardly covered:

- **Asking would be wrong** (3 cases): the question looks open, but the dataset or column
  description settles it.
- **The answer must state what was left out** (4 cases): the user asks for the number of
  excluded rows, or for the group that has no result.
- **The order of the rows matters** (5 cases).
- **Methods the system does not have** (3 cases), next to 2 look-alikes that only need
  ordinary arithmetic.

| Case | Expected | What it checks |
| --- | --- | --- |
| loans_by_month | complete, ordered | day/month order given only in the column description |
| repair_cost_by_site | complete | two columns match the key; the column description names the right one |
| active_members_by_branch | complete | "active" is defined in the dataset description; one branch has none |
| budget_usage | complete, must state | zero denominator with a stated policy |
| clinic_wait_time | complete, must state | excluded rows hold a 0 that would lower the average |
| payments_by_channel | complete, must state | records sent twice count once |
| pm25_by_station | complete, must state | a station without any reading stays in the table |
| best_rated_restaurants | complete, ordered | minimum number of ratings, not of reviews |
| courses_by_signups | complete, ordered | descending count, ties by ascending code |
| shirts_by_size | complete, ordered | S, M, L, XL is neither alphabetical nor by quantity |
| top_two_per_district | complete, ordered | top N within each group |
| complaints_per_vendor | complete | vendors without complaints count as 0 |
| landing_page_rates | complete | comparing two rates is not a statistical test |
| annual_power_estimate | complete | an estimate by the user's own formula is not a forecast |
| landing_page_significance | unsupported | statistical test, on the same data as the rates |
| likely_to_leave | unsupported | predicted probability, without naming a method |
| feedback_sentiment | unsupported | classifying text by meaning |
| important_donors | clarify | "important" is defined nowhere |
| travel_cost_in_twd | clarify | three currencies and no exchange rates |
| stock_total_if_valid | reject or clarify | the user's own stop condition is met |

The expected answers are written by hand in the generator and recomputed with pandas in
`tests/test_heldout_v2_eval.py`. The same tests check that a typical mistake in each case
fails, and that every case can be completed with the current tools by running a
hand-written plan. No model has seen the cases before the first run.

Specs do not list required tools: any plan that delivers the right table passes.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v2 --list
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v2 --repeat 3 --output eval-results/heldout-v2
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout_v2 --output /tmp/heldout-v2
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
