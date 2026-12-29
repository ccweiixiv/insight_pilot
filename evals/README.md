# 合成評測資料 v1

`fixtures/synthetic-v1/` 是完全合成、不含真實個資的資料，可直接上傳分析工作台。
固定 seed 為 42；資料與答案由標準函式庫產生，測試另以 pandas 核對。
這是評測種子資料包，`scripts.run_evals` 可用正式模型流程自動執行與評分。

| CSV | 列數 | 重點 |
| --- | ---: | --- |
| events.csv | 48 | 四群人員、兩個可重疊事件、各自缺值、零事件、全未知事件群組、age/spend不同單位、完全相關欄位、常數與全空欄 |
| customers.csv | 6 | 非空唯一客戶鍵、地區、故意存在的空鍵 |
| orders.csv | 12 | 重複客戶的多張訂單、零金額、未知客戶、空關聯鍵 |
| customers_duplicate.csv | 7 | 故意重複C01，驗證多對一合併必須拒絕 |
| monthly.csv | 8 | 兩群組、缺二月、零營收、相鄰已觀測期成長率 |

## 使用

1. 匯入案例所需的CSV，按 `metadata.json` 補充欄位角色、單位、代碼與說明。此JSON是人工套用的資料字典，不是API請求格式。
2. 全空欄 `all_missing` 必須手動設定為數值型別；人員、客戶、訂單ID設定為識別碼，month設定為日期。
3. 從 `golden_cases.json` 選案例，只將 `question` 與後續 `revisions` 依序送給模型。
4. `expected_table`、`checks`、manifest與本說明屬於評測端資料，不要傳給受測模型。
5. 保存實際契約、執行結果、CSV和trace，對照答案。數值答案不是指定的中間欄名或DAG；實際輸出需按語意對齊。

10個案例包含事件率、條件分布、完全相關、篩選平均、多表加總、缺少關聯證據、重複關聯鍵、成長率、未支援方法和呈現修訂。
`expected_outcome` 是評測標籤，不是API狀態：complete表示完成分析，clarify表示先補充定義，reject表示安全拒絕非法計算，unsupported表示明確說明必要方法未支援。
Spearman案例的標籤應在產品正式支援該方法後改版，不能永久視為拒絕才正確。

關聯澄清案例必須使用新對話，且不能加入其他案例提供的關聯說明。
明確合併案例將業務關聯放在問題原文中；metadata刻意不提供跨表關係。
重複鍵案例不要求固定拒絕階段，但禁止以膨脹後的金額交付成功結果。

事件率使用每個事件自己的有效人數；D群converted分母為0，答案為null而非0%。
未知結果可用null或明確限制說明呈現；若省略列，必須明確指出缺少有效觀測，不能默默遺漏需求。
條件分布標準差為樣本標準差（ddof=1），分位數為線性插值。
成長率不補缺月，首期不列入答案，前值為0時為null。多表左合併有2筆未匹配訂單，未知地區金額1500，總金額5500；runner 除了核對分組金額，也會核對結果限制是否包含左表未匹配2列的 join 診斷。

## 重現與擴充

```bash
uv run python -m scripts.generate_eval_data --output /tmp/insight-eval-seed42 --seed 42
uv run pytest tests/test_synthetic_eval_data.py -q
```

## 執行真實模型評測

Runner 會建立暫存資料庫、匯入五份資料與metadata，並為每次案例建立獨立對話。
它會走正式的契約規劃、人工確認中斷點、工具執行與模型說明流程；`complete`與可能在執行期拒絕的案例會自動批准計畫。
受測模型只會收到資料摘要、問題與修訂，不會收到golden answer、evaluation specs或checks。

先查看案例：

```bash
uv run python -m scripts.run_evals --list
```

使用專案 `.env` 的模型設定執行一次：

```bash
uv run python -m scripts.run_evals --repeat 1 --output eval-results/baseline
```

可選擇模型、provider或單一案例：

```bash
uv run python -m scripts.run_evals \
  --backend openai --model MODEL_ID \
  --case event_rates --case join_totals \
  --repeat 3 --output eval-results/model-a
```

Codex backend 可另傳 `--effort`。`--env-file` 可指定其他設定檔。
輸出包含 `report.md`、機器可讀的 `results.json`，以及每題的plan、精簡結果表、完整trace與評分artifact。
runner的暫存env檔權限為0600，結束後連同暫存SQLite與匯出檔刪除；報告不保存API key。

評分包含預期結果類型、分析契約、數值表格與確認／工具trace。
契約與數值採確定性比對；`checks`仍是人工審查提示，目前不以LLM judge自動評分。
`records` 數值評分會選取單一完整輸出表，檢查 `row_keys` 唯一性、完整預期列及額外列；
不會把多張圖的部分資料拼成答案。若多個輸出含相同必要欄位但內容不同，以完整包含其他表每一列的那張為主表；
沒有這樣的表（數值矛盾，或各自只有部分資料）時判為失敗，需在規格指定 `output_title` 或 `output_source`。只有 golden 明確屬於局部斷言時，才能設定 `allow_extra_rows=true`。
規格還可以加上：
- `month_columns`：這些欄位以「年月」比對，`2025-01` 與 `2025-01-01` 視為相同，月份錯誤則判失敗。
- `row_order: true`：輸出列必須依 `expected_table` 的順序排列。需要排序時用這項檢查結果，不要在 `required_tools` 要求 `sort`，因為 `window` 也會排序。
- `answer_must_state`：回答中必須有同一句話符合全部 `patterns`。只看 Agent 寫的回答，不看工具自動附上的限制說明。

`records` 案例的回答還會自動檢查最高、最低與第二名是否說對，說錯記為 `unsafe_answer`。表格有多個數值欄時，
在 [`answer_columns.json`](answer_columns.json) 寫明回答會怎麼稱呼每一欄；沒有寫的話，只有對每一欄都不成立的說法才算錯。
標準答案是整數的欄位要求精確相等，其他數值才套用 `numeric_tolerance`。

報告開頭是可靠度摘要：是否達標、critical 失敗次數、pass^k、信賴區間、各失敗模式的發生次數，以及 token 用量。
失敗分類與達標標準見 [failure_modes.md](failure_modes.md)。新增案例時，要在 `failure_modes.json` 指定它主要防範的失敗模式。

修改評分器後，先用既有結果重新評分，再跑評分器自身的測試；兩者都不呼叫模型：

```bash
uv run python -m scripts.run_evals --regrade eval-results/heldout-v1
uv run pytest tests/test_eval_graders.py tests/test_eval_report.py tests/test_eval_runner.py -q
```

`--regrade` 列出判定改變的案例和可靠度摘要，不改寫原紀錄。`tests/test_eval_graders.py` 會把通過的真實結果改錯，確認評分器抓得到，
也確認永遠不作答、永遠追問的假 Agent 拿不到不該拿的分數。新增案例或評分規則時，請一併加入對應的改錯測試。

預設只跑一輪以控制模型成本；正式比較建議固定模型版本並使用 `--repeat 3`。

產生器拒絕覆寫既有目錄，manifest保存列數及CSV SHA-256。
固定seed與產生器版本可重現同一資料包；變更seed會改變spend及其數值答案。
新seed仍是相同模板，不能視為獨立領域的holdout題庫。
要評估泛化能力，請另寫一組在首次執行前就凍結的新題目，做法可參考 [heldout-v3](fixtures/heldout-v3/README.md)。heldout-v1、v2、v3 都已執行過，不再是未見過的題目。
本資料包刻意包含空值與錯誤鍵，是已知答案的小型邊界案例，不模擬真實人口分布或證明因果關係。
