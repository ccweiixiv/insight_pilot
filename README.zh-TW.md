# Insight Pilot

[![CI](https://github.com/ccweiixiv/insight_pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/ccweiixiv/insight_pilot/actions/workflows/ci.yml)

[English](README.md) | 繁體中文

**讓 LLM 規劃資料分析，但不讓它寫程式。** 使用者以自然語言提問，Agent 只能從 17 種有型別的工具中組合出分析 DAG；程式先驗證結構、型別、資料血緣與資源上限，使用者確認計畫後，才由 pandas 逐步執行並產生互動圖表與報告。

> *An agent-assisted data analysis workbench. The LLM plans a typed, statically validated DAG of analysis tools instead of generating code; a human approves the plan before pandas executes it, and every number in the result is traceable to a step.*

<img src="docs/images/demo.gif" alt="真實 Agent 錄影：以兩份資料比較各地區營收時，先追問哪些訂單狀態計入營收，再顯示含合併與工具步驟的計畫，確認後執行並畫出長條圖">

<sub>真實 Agent 執行錄影，不是示範模式（Codex SDK 的 gpt-5.6-luna）。要求以訂單與客戶兩份資料比較各地區營收時，Agent 先追問哪些訂單狀態算營收，再規劃 filter → join → aggregate 的 DAG；確認前不執行，未匹配的訂單會列入限制而不是被默默丟掉。等待模型的時間已加速並標示。以 `node scripts/record_demo.mjs` 重新錄製。</sub>

## 為什麼做這個

「讓 LLM 直接寫 pandas／SQL」的工具很方便，但在業務資料上，最危險的錯誤往往是**靜默**的：

- 多對多 join 讓金額重複計算而膨脹
- 累計值（YTD）被當成單期值直接相減
- `03/04/2024` 這類日期格式有歧義，模型直接猜一種
- 比例的分母在 join 或 reshape 之後才計算，已經被展開

這些錯誤產生的圖表看起來完全正常。Insight Pilot 的目標是：**每個數字都能追溯到明確的計算步驟；遇到不明確的地方就停下來問，而不是猜。**

## 運作方式

```mermaid
flowchart LR
    Q["問題 + 資料與欄位說明"] --> I["需求整理<br/>Agent"]
    I -->|定義不明| C["追問使用者"]
    C --> I
    I --> P["組合分析 DAG<br/>Agent · 17 種工具"]
    P --> V["程式驗證<br/>結構 / 型別 / 血緣 / 資源"]
    V -->|可修正，最多三輪| P
    V --> R["計畫審核<br/>Agent"]
    R --> H{"使用者確認<br/>LangGraph interrupt"}
    H -->|同意| E["逐步執行<br/>pandas，不呼叫模型"]
    E --> F["結果審核<br/>Agent"]
    F --> O["Plotly 圖表 / CSV / HTML 報告"]
```

完整節點、驗證規則與持久紀錄見 [docs/langgraph-flow.md](docs/langgraph-flow.md)。

## 關鍵設計決策

| 決策 | 原因 | 代價 |
| --- | --- | --- |
| **LLM 產生計畫，不產生程式碼**。DAG 只能使用 `filter`、`join`、`aggregate`、`window`、`reshape` 等 17 種工具，公式是型別化的樹，不接受 Python、SQL 或任意字串。 | 計畫可以在執行前被靜態檢查，也沒有執行任意程式碼的安全風險。 | 表達力受工具目錄限制。目錄無法表達的需求會明確回報 unsupported，並另做一次能力診斷，而不是硬做。 |
| **執行前由使用者確認，執行中不呼叫模型**。確認後 DAG 即固定，每步只做程式檢查；全部完成後模型才做一次整體審核。 | 結果可重現，成本與延遲有上限，使用者看到的計畫就是實際執行的計畫。 | 多一次人工互動；中間結果有問題時需修訂並重新確認。 |
| **執行前做靜態語意檢查**（`backend/semantics.py`）。推導每張中間表的欄位型別、可空性、來源血緣、單位與分組粒度。 | 在算之前就擋下混用單位、展開後重複計數、粒度遺失等錯誤。 | 只依賴資料值的條件（例如鍵值唯一性）仍須在執行時檢查。 |
| **寧可追問，不猜測**。日期或業務期間有歧義、跨表關聯不明時要求補充；預設拒絕多對多 join；空鍵不匹配，未匹配筆數列入結果限制。 | 把「錯但看起來對」的結果，換成「需要補充」或「安全拒絕」。 | 遇到模糊問題時，互動輪數變多。 |
| **全程可追溯、可重現**。每次分析保存資料版本快照；資料說明或型別變更後，舊計畫必須重新規劃。每次模型呼叫、token 與工具摘要都存成 trace，可在介面查看。 | 任何結果都能回答「用的是哪一版資料、經過哪些步驟、模型看到什麼」。 | 需要額外的 SQLite 儲存與版本檢查邏輯。 |

執行範圍有明確上限：最多 48 步、12 個輸出，單張中間表最多 100 萬列；背景工作使用固定大小的 worker pool，並設有逾時與重啟後復原機制。

## 技術棧

- **後端**：Python 3.12、FastAPI、LangGraph（SQLite checkpoint 與 human-in-the-loop interrupt）、LangChain、pandas／pyarrow、Plotly
- **前端**：React 19、TypeScript、Vite
- **模型**：OpenAI 相容 API（需支援工具呼叫與結構化輸出），或 Codex SDK；另有不需金鑰的示範模式
- **品質**：pytest、ruff、Playwright 端到端測試、真實模型評測 runner，並以 GitHub Actions 執行 CI

## 評測

`scripts/run_evals.py` 會用正式流程（規劃 → 確認 → 執行 → 審核）跑每個案例，並分別依結果類型（complete／clarify／reject／unsupported）、契約、數值答案與 trace 評分。受測模型不會看到標準答案。

### 未見過的題目：heldout-v3（每題 3 輪）

2026-12-27，commit `ee3c5ee`（乾淨工作目錄），Codex SDK 的 gpt-5.6-luna，effort medium。[heldout-v3](evals/fixtures/heldout-v3/README.md) 是 16 題新題目，在 Agent 最後一次修改之前就已 commit，也從未執行過。這是首次執行。

| 單輪通過 | 3 輪全過的題目（95% 區間） | 判定 |
| ---: | ---: | --- |
| 44／48 | 13／16（57%–93%） | **未達標** |

沒有任何一次交付錯誤的數字。4 次失敗來自 3 題：

- **答案正確但評分器無法判讀，2 次。** 回答有點名兩家沒有列入的分店，但分成兩行寫，而評分規則一次只看一行。修正規則後，同一批紀錄是 46／48、14／16 題（64%–97%），仍低於標準。
- **正確的審核意見被放掉，1 次。** 計畫會讓沒有人全部及格的班級留空，而不是 0。計畫審核有指出，但它寫給程式查核的狀況和真正的疑慮不完全相同，計畫因此通過。使用者確認之後，最終審核才擋下，沒有交付結果。
- **計畫審核前後矛盾，1 次。** 先因為移動平均要求滿 3 個月而退回，下一份計畫又因為沒有要求滿 3 個月而退回。

要求不支援方法的 6 次全部拒絕，該追問或中止的 6 次全部停下。Agent 沒有依這次結果做任何修改。

### 前一組未見過題目的首次執行：heldout-v2（每題 3 輪）

2026-12-24，commit `b30cf3a`（乾淨工作目錄），Codex SDK 的 gpt-5.6-luna，effort medium。[heldout-v2](evals/fixtures/heldout-v2/README.md) 是 20 題新題目，在任何模型看過之前就已 commit。這是首次執行。

| 單輪通過 | 3 輪全過的題目（95% 區間） | 判定 |
| ---: | ---: | --- |
| 51／60 | 16／20（58%–92%） | **未達標** |

9 次失敗來自 4 題：

- **交付錯誤結果，3 次。** 問每個賽區成績最高的 2 位選手，3 輪都給成最低的 2 位。`window` 工具一律由小到大排序，會忽略前一步的降冪排序，工具說明沒有寫明，兩次模型審核也都放行。回答文字有指出名次看起來不一致。
- **可以完成卻中止，5 次。** 2 次是規劃器找不到能通過審核的方式來說明排除筆數；3 次是最終審核退回正確的計算：2 次因為它看不到逐列數值，1 次因為月份格式。
- **答案正確但評分器無法判讀，1 次。** Agent 多附了一張欄位相同的表。評分規則在執行前就已固定，所以仍計為失敗；這題另外兩輪本來也失敗。

要求不支援方法的 9 次全部正確拒絕，該追問或中止的 9 次全部停下，也沒有任何一次不必要的追問。2026-12-29 加上最高與最低的檢查後重評，另有 2 次 `payments_by_channel` 表格正確、文字卻說錯最高的付款方式。題目刻意偏重已知的弱點，因此也不能當成日常問題的準確率。從現在起 heldout-v2 就是回歸集。

**之後的修正**：commit `dc556ce` 讓 `window` 可以明列排序方向。在修正前就寫好的 6 題新題目 [ranking-v1](evals/fixtures/ranking-v1/README.md) 上，錯誤排名從 18 次中的 5 次降到 0，通過次數從 11 次增為 15 次。但它仍未達標（3 輪全過的只有 4／6 題），因為計畫審核會追問資料中不存在的同分情況。

commit `18104c4` 讓上傳檔案時不再猜測日月順序：只有一種讀法能套用到整欄時才轉成日期，否則保留原文字。在修正前就寫好的 8 題新題目 [dates-v1](evals/fixtures/dates-v1/README.md) 上，讀錯日期或順序不明卻直接猜的次數，從 24 次中的 14 次降到 0，通過次數從 1 次增為 13 次。當時仍未達標（3 輪全過的只有 3／8 題），主要是因為沒有工具能把日期寫成 `YYYY-MM` 文字，正確的合計會被最終審核退回。commit `be34ed4` 讓 `cast` 可以這樣輸出，dates-v1 因此達標：24 次全過，8／8 題。這些數字來自開發修正時用的同一批題目。`18104c4` 之前上傳的檔案會保留舊的日期，需要重新上傳。

### 回歸集結果（每題 3 輪）

2026-12-30，commit `c173d7a`（乾淨工作目錄），Codex SDK 的 gpt-5.6-luna，effort medium。達標標準是：沒有任何一次交付錯誤或未經確認的結果，而且回歸集至少 90% 的題目 3 輪全部通過（詳見 [evals/failure_modes.md](evals/failure_modes.md)）。

| 評測集 | 內容 | 單輪通過 | 3 輪全過的題目（95% 區間） | 判定 |
| --- | --- | ---: | ---: | --- |
| [dates-v1](evals/fixtures/dates-v1/README.md) | 8 題，上傳檔案中以文字書寫的日期 | 24／24 | 8／8（68%–100%） | 達標 |
| [heldout-v1](evals/fixtures/heldout-v1/README.md) | 9 題，問題只描述業務定義，不指定工具 | 27／27 | 9／9（70%–100%） | 達標 |
| [synthetic-v3](evals/fixtures/synthetic-v3/README.md) | 8 個邊界案例（union、broadcast、YTD 轉季增、空鍵 full join、分箱、reshape、日期歧義、重複鍵），加上 8 個公開真實資料切片（UCI、SEC、台灣金融指標等） | 48／48 | 16／16（81%–100%） | 達標 |
| [heldout-v2](evals/fixtures/heldout-v2/README.md) | 20 題，已不是未見過的題目 | 60／60 | 20／20（84%–100%） | 達標 |
| [heldout-v3](evals/fixtures/heldout-v3/README.md) | 16 題，已不是未見過的題目 | 47／48 | 15／16（72%–99%） | 達標 |
| [ranking-v1](evals/fixtures/ranking-v1/README.md) | 6 題，結果取決於排序方向 | 17／18 | 5／6（44%–97%） | **未達標** |
| [boundary-v1](evals/fixtures/boundary-v1/README.md) | 4 題，檢查「系統做不到」與「一般計算」的界線 | 12／12 | 4／4（51%–100%） | 達標 |
| [terms-v1](evals/fixtures/terms-v1/README.md) | 8 題，業務名詞有定義與沒有定義的情況 | 24／24 | 8／8（68%–100%） | 達標 |
| [answers-v1](evals/fixtures/answers-v1/README.md) | 4 題，最高與最低的資料列都在回答步驟看得到的前 8 列之後 | 11／12 | 3／4（30%–95%） | **未達標** |
| [asides-v1](evals/fixtures/asides-v1/README.md) | 4 題，指定了表格欄位，又要在回答裡說明一個數字 | 12／12 | 4／4（51%–100%） | 達標 |
| [units-v1](evals/fixtures/units-v1/README.md) | 10 題，把數值換算成另一種單位，其中 3 題是不需換算的對照題 | 30／30 | 10／10（72%–100%） | 達標 |
| [followups-v1](evals/fixtures/followups-v1/README.md) | 10 題追問，其中 4 題是不該沿用前文的對照題 | 30／30 | 10／10（72%–100%） | 達標 |

合計單輪 342／345、題目 112／115，12 個評測集中有 2 個未達標，沒有交付錯誤的結果。執行當時的評分是 341 與 111：`revenue_as_stored`（units-v1）有一次正確地說「再其次為」第三名，評分器卻當成第二名。評分器已修正，所有留存的回答中只有這一筆的判定改變。

3 次失敗都是問題可以回答，最終審核卻在使用者確認後才擋下：

- `visitors_by_month`（answers-v1）：數字都對，但結果表把 `total_visitors` 放在 `month` 前面，與使用者列出的順序不同。
- `three_month_average`（heldout-v3）：計畫審核先退回了正確的計畫，改過的計畫在月份不足時也算平均。最終審核擋得對。
- `running_deposits`（ranking-v1）：計畫沒有依要求把月份寫成 YYYY-MM，計畫審核沒有發現。

**之後的修正**（`5b539e0`）：計畫給使用者確認前，程式會把指定的欄位照使用者列出的順序排好；只知道到月份或季度的日期就照那樣寫，不再顯示成 1 日零時。因此失敗的那兩份計畫，整理後各送最終審核 3 次都通過；1,730 份留存的計畫中有 34 份的表格改變，執行結果全部仍然正確。修正後還沒有重跑完整評測。

**`ee64a62` 之後的修改：** 上一次完整執行（2026-12-28，`ee64a62`，不含 followups-v1）為單輪 308／315、題目 99／105；同樣這 11 組，`c173d7a` 為 312 與 102。題目數的差距在誤差範圍內，無法判定整體是否變好，但各項修改都有單獨量測：

- **最高與最低的資料列**：輸出表有 2 列以上就會交給回答步驟。`ee64a62` 有 3 次表格正確、文字卻說錯最高或最低的是哪一列（`payments_by_channel` 2 次、`spend_by_age_group` 1 次），這次 0 次。
- **追問**：用公開檔案試用時，追問的回答曾兩次漏掉前面談的產業。`699beb6` 起，規劃時會把前面的問題與已確認的條件放進這次的需求。followups-v1 需要前文的題目從 7／18 進步到 16／18，在 `c173d7a` 為 18／18。做法是看著這同一組題目選出來的；`other_method` 在 `699beb6` 曾 3 次漏掉 2 次條件，之後沒有再針對它修改，所以仍可能發生。
- **查核資料狀況的方向**（`c173d7a`）：審核擔心「可能沒有這種資料」時，程式有兩種寫法會查反，把正確的計畫擋下。重放 426 筆留存的審核，多放行 36 個計畫，執行結果全部正確，也沒有新擋下任何計畫。

`ee64a62` 的另外 4 次失敗是 Agent 停下來沒有給答案（`revenue_growth_by_month`、`churn_rate_by_plan`、`students_passing_all`、`closing_stock`），這次都通過，但沒有針對它們修改。

**`ee3c5ee` 之後的修改：** 換算單位時，規劃器只寫明兩個單位，倍數由程式計算。用公開檔案試用時，仟元換億元曾有一次多了十倍，兩次模型審核都沒有發現。units-v1 就是為此而寫：修改前 29／30，其中一次數值多了十倍；修改後 30／30。舊的評測集沒有任何計畫用到新的換算功能，只能檢查其他部分有沒有變差。在這 10 個舊評測集上，依目前的評分規則，`ee3c5ee` 為單輪 281／285、題目 91／95，`ee64a62` 為 278 與 89，差距太小，無法判定好壞。

以下兩次較早的完整執行是當時的評分。加上最高與最低的檢查後，`ee3c5ee` 為 235／237、77／79，`7e5cd16` 為 219／225、70／75；多出的失敗都是 `payments_by_channel` 說錯最高的付款方式，所以 heldout-v2 在這兩次也不算達標。下文提到的 `64e8004` 則由 235／237 變為 234／237。

`ee3c5ee` 的完整執行（2026-12-27，不含 heldout-v3）為單輪 236／237、題目 78／79，當時判定所有評測集都達標。失敗的一次是 `duplicate_key_assertion`：使用者要求編號重複就中止，資料也確實重複。計畫是對的，但計畫審核三次都因為「檢查會不通過」而退回。Agent 最後有停下，但不是因為使用者指定的理由。

2026-12-27 稍早在 `7e5cd16` 的完整執行為單輪 221／225、題目 71／75（當時還沒有 asides-v1），4 次失敗都是計畫審核擋下正確的計畫。從那次到 `ee3c5ee` 的修改：

- **計畫審核對資料的疑慮改由程式查核。** 審核只看得到欄位摘要，以前會因為資料中不存在的狀況（分母為 0、缺少月份）擋下計畫。現在它必須寫明是哪種狀況，由程式在來源資料中尋找；全部都沒有出現就放行。
- **要在回答裡說明的數字，單獨輸出成一張小表。** 以前不論單獨計算、併入結果表或省略不算，計畫都會被退回。asides-v1 就是為此而寫：修改前 10／12，修改後 12／12。
- 告訴計畫審核最高與最低的資料列會另外提供，以及幾項關於 join、欄位改名與空字串的事實。
- 使用者指定的輸出欄名不再被當成資料裡應該已有的欄位。`64e8004` 的完整執行（單輪 235／237）中，`top_two_per_district` 因此 3 輪失敗 2 輪。
- 審核意見中與資料無關的問題改寫在獨立欄位，有填就一定退回。以前會和資料疑慮一起被放掉。
- 模型回覆不是合法 JSON 時會重問一次。完整執行中沒有遇到這種回覆，所以只有單元測試驗證過。

[review-v1](evals/review-v1/README.md) 只測計畫審核，用 42 份挑選過的計畫，每份 3 次。每次執行前都先訂好標準：

| Commit | 擋下正確計畫（共 78 次） | 放行錯誤計畫（共 48 次） | 標準：最多 12 與 3 |
| --- | ---: | ---: | --- |
| `c8e22b3`，加入查核之前 | 32 | 3 | 未達標 |
| `525421c` | 19 | 0 | 未達標 |
| `381a5e2` | 4 | 3 | 達標 |
| `be0a3db` | 0 | 3 | 達標 |
| `0f9fde8` | 1 | 4 | 未達標 |
| `8ac48da` | 4 | 4 | 未達標 |
| `64e8004` | 1 | 0 | 達標 |
| `ee3c5ee` | 6 | 0 | 達標 |
| `ee64a62` | 5 | 0 | 達標 |
| `c173d7a` | 4 | 1 | 達標 |

後面幾版都是看過前幾版的錯誤後才修改的，所以這些分數不能代表對沒看過的計畫也一樣準。

**已知弱點：** 程式是依審核寫明的狀況去查來源表。審核若寫錯狀況，或該狀況要計算後才看得出來，正確的意見就可能被放掉。`ee3c5ee` 的完整執行中，39 次放行的結果全部正確；heldout-v3 首次執行的 11 次中有 1 次不是。`ee64a62` 的 45 次中有 43 次正確，另外 2 次由最終審核擋下，其中 1 次擋得對。`c173d7a` 有 46 次執行曾這樣放行，45 次結果正確，另 1 次是上面的欄位順序問題。

再前一次完整執行（2026-12-26，commit `2f542ea`）為單輪 174／189、題目 52／63；用 2026-12-27 修正後的評分規則則是 176 與 53，並有 1 次交付未經確認的結果。從那次到 `7e5cd16` 的主要修改：

- 工具可以取最早／最晚的日期，以及依文字 ID 只保留一列。
- 最終審核可以看到每張輸出表的前 8 列。之前它看不到哪個部門的預算是 0，因此退回正確的結果。
- 輸出表有 2 列以上時，撰寫回答的步驟會收到每個數值欄最高與最低的資料列，由程式依完整表格算出。之前有一份 13 個月的回答說錯最低的月份，而當時的評測集都抓不到；answers-v1 就是為此而寫。這原本只用於超過 8 列的表，但 3 列的表也會說錯：只重跑撰寫回答的步驟，兩題各 20 次，說錯排名的次數從 40 次中的 8 次降到 0。
- 顯示計畫之前，程式會設定成長率圖表的百分比軸，並從使用者指定了欄名的表格移除輔助日期欄。以前這些會在使用者確認之後才被最終審核退回。
- 兩條評分規則不再誤判正確答案：時間序列改看列順序，不再規定要有 `sort` 步驟；附帶的表若只是重複主表的資料列，也可以接受。

terms-v1 首次執行（commit `1e25e3d`）為 23／24，之後改寫了一題可以有兩種解讀的問法。

**這些不是對未見過題目的準確率。** Agent 曾依這些評測集的失敗修改過；近期對未見過題目的結果，只有上面 heldout-v3 與 heldout-v2 的首次執行。題數也少，區間很寬。

### 開發期間的單輪結果

| 評測集 | 結果（每次 1 輪） |
| --- | --- |
| [synthetic-v2](evals/fixtures/synthetic-v2/README.md)（8 題，已併入 v3） | 4 次：7 → 5 → 6 → 8／8 |
| synthetic-v3 | 7 次完整執行：11 → 14 → 15 → 14 → 15 → 15 → 16／16 |
| heldout-v1 | **首次執行、未針對調整：8／9**；修正後重跑 9／9 |

這些是邊開發邊調整的結果，多數在未 commit 的工作目錄上執行。除了 heldout-v2，heldout-v1 的首次執行是唯一未經調整的分數，失敗的是真實缺陷：兩個欄位都可能是會員關聯鍵時，Agent 自行假設其中一個而沒有追問。現在由程式檢查攔下：另一個欄位對關聯鍵覆蓋得一樣好、而使用者沒有指明對應時，計畫驗證會停下來追問。

評測方法與案例設計見 [evals/README.md](evals/README.md)；保留在 repo 中的早期執行快照與解讀見 [eval-results/README.md](eval-results/README.md)。上面 3 輪結果的完整紀錄沒有放進 repo，可用該 commit 自行重跑，但模型輸出每次會有差異。

## 啟動

需要 Python 3.12、[uv](https://docs.astral.sh/uv/) 與 Node.js 20 以上。

```bash
cp -n .env.example .env
uv sync --group dev
cd frontend && npm install && cd ..
uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

另開終端機執行：

```bash
cd frontend
npm run dev
```

打開 `http://127.0.0.1:5173`。預設 `DEMO_MODE=true`，不用金鑰即可驗證上傳、計畫確認、繪圖與匯出。示範模式通常依欄位型別產生簡單計畫；明確的相關矩陣需求可直接使用固定分析流程，不會進行完整的模型推理。

<table>
  <tr>
    <td width="50%"><img src="docs/images/demo-plan.png" alt="分析計畫：列出要回答的問題與呈現方式，等待使用者確認後才執行"></td>
    <td width="50%"><img src="docs/images/demo-result.png" alt="分析結果：各地區每月營收的分組長條圖，可下載 CSV 與 HTML 報告"></td>
  </tr>
  <tr>
    <td>① 先產生分析計畫，使用者確認或修改後才執行</td>
    <td>② 執行後產生互動圖表，可下載 CSV 與 HTML 報告</td>
  </tr>
</table>

<sub>以上為不需 API 金鑰的示範模式畫面。示範模式只依欄位型別與關鍵字建立簡單計畫，適合試用介面，不代表 Agent 的規劃能力。</sub>

後端啟動時會自動讀取專案根目錄的 `.env`，其中設定優先於啟動程序繼承的同名環境變數。要啟用真實 Agent，把 `DEMO_MODE` 改為 `false`，再選擇以下模型後端，然後**重新啟動後端**：

- `LLM_BACKEND=openai`（預設）：填入 `OPENAI_API_KEY`、`OPENAI_MODEL`，必要時設定 `OPENAI_BASE_URL`。服務須支援工具呼叫與 LangChain 結構化輸出。
- `LLM_BACKEND=codex`：使用 [Codex Python SDK](https://learn.chatgpt.com/docs/codex-sdk)，先在啟動後端的同一個使用者環境執行 `codex login`。`CODEX_MODEL` 可留空以使用 Codex 設定的預設模型；`CODEX_REASONING_EFFORT` 可留空沿用模型預設，或設為 `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`、`ultra`；`CODEX_TIMEOUT_SECONDS` 預設為 120 秒。Codex 僅負責結構化規劃與文字生成，不會接管分析工具或在不同呼叫間保留 thread。

背景規劃與執行共用固定大小的 worker pool；`AGENT_MAX_WORKERS` 預設為 2，`AGENT_RUN_TIMEOUT_SECONDS` 預設為 300 秒並套用於每次規劃或確認後執行。超時會停止後續模型與工具步驟並將 run 標成失敗。服務啟動時，先前停在 `planning` 或 `running` 的中斷工作會標成可重試的失敗；等待使用者確認的計畫不受影響。`GET /api/metrics` 另回報各階段的排隊與工作耗時。

兩種後端不會自動互相備援。前端會定期重新查詢模式；`GET /api/health` 會回傳目前的 `llm_backend`、`llm_model`、`llm_effort`、`llm_configured`、`agent_max_workers`、`agent_run_timeout_seconds` 與不含認證資訊的 `llm_error`。

Docker 使用 Codex SDK 時，容器必須以唯讀方式取得已登入的 Codex 認證目錄，例如將主機的 `~/.codex` 掛載至容器執行使用者的 `~/.codex`。不要把認證檔複製進映像；API 模式則繼續以環境變數提供金鑰。

## 資料管理與分析對話

1. 在「資料管理」匯入 CSV 或 Excel。上傳後停留在編輯頁，補充資料集說明及欄位意義、單位、代碼定義，再按「保存說明」。說明可留空；修改型別或角色不會清除已保存說明。
2. 到「分析對話」建立新對話，按「選擇資料」搜尋、預覽並加入一份或多份資料。新對話可先不選資料，但送出問題前須至少加入一份。
3. 提問後先確認來源與計畫。跨表計畫會列出合併欄位、方式及一對一／多對一關係；必要關聯不明時會請你補充，再重新規劃。確認前不執行分析步驟，也不繪圖。
4. 沒有進行中或待確認計畫時，可增減對話資料；修改只影響後續分析。不同對話可重複使用同一份資料，歷史對話可從列表恢復。

多表分析需要 `DEMO_MODE=false` 與可用模型。工具按獨立來源處理資料，來源代號為 `data_<dataset_id>`，多表欄位引用為 `data_<dataset_id>::<column>`；不依資料列位置假定兩表已對齊。`join` 可使用共同 `on`，或不同欄名的 `left_on`／`right_on`，支援 left／inner／full 與 one-to-one／many-to-one／one-to-many；預設拒絕多對多。空關聯鍵不匹配，未匹配列數列於限制。

欄位說明的 AI 建議由 `COLUMN_AI_SUGGESTIONS_ENABLED=false` 控制。改為 `true` 並重新啟動後端後，若真實模型已設定，介面會顯示「產生 AI 建議」。建議僅使用欄位摘要與最多三個樣本值，先顯示草稿，由使用者勾選套用、修正並保存；不會自動覆蓋定義。AI 不可用時仍能手動編輯。

每次分析保存資料来源、版本及說明快照。修改說明、型別或角色會遞增版本；舊計畫執行前若版本不符，須重新規劃。已完成的結果與報告保留原來源。資料的「封存」會從資料庫可選清單移除，但保留資料檔案、歷史對話及匯出；對話含已封存來源時，須先從對話移除才能再提問。進行中或待確認計畫使用的資料不能封存。

啟動時會自動將既有單表對話遷移至多來源關聯表，並保留舊計畫。型別修改使用新的 parquet 檔案，避免同時執行的分析讀到混合版本；舊檔案目前保留，不會自動回收。原型仍以單機、單人使用為目標。

## Agent 規劃的可組合 DAG

真實 Agent 的單表與多表分析共用 `workflow_version=2` 流程：整理業務需求 → Agent 組合 DAG → 程式驗證結構、型別、血緣與資源 → Agent 整體審核 → 使用者確認 → 執行 → Agent 最終審核 → 圖表與匯出。需求不必先符合固定分析契約，也沒有固定 compiler 配方。

- 工具目錄為 `filter`、`project`、`cast`、`derive`、`date`、`aggregate`、`window`、`join`、`broadcast`、`union`、`reshape`、`sort`、`limit`、`bin`、`distribution`、`correlation`、`assert`。公式使用型別化樹，支援受控文字 `concat` 建立複合分組，不接受 Python、SQL、script 或任意程式字串。
- 型別轉換在 DAG 內完成。部分失敗可依計畫停止或保留空值並揭露筆數；全部非空值都無法轉換時停止。日期格式或業務期間有歧義時要求補充，不靜默猜測。
- `window` 明列分組、排序、窗口與期間連續性；首筆預設空值。累計值轉單期由日期、視窗與條件公式組合，缺少中間期間時不跨期相減。
- 計畫最多48步、12個輸出。單張中間表最多100萬列／400萬儲存格，仍保留的表合計最多1,200萬儲存格，圖表輸入最多5,000列。空 join 鍵不匹配，預設拒絕多對多；`row_count` 與非空 `count` 分開。使用者明確指定輸出欄名時，至少一張輸出表必須逐字使用這些欄名，否則退回重新規劃。
- 需求結構輸出不合 schema 時會附原候選與診斷修正，最多三輪，不因單次 intent／clarification／unsupported 三選一格式錯誤直接終止。DAG 規劃與語意修正亦最多三輪；相同 DAG 與相同錯誤重現即停止。規劃階段模型自行宣告 unsupported 不會直接變成 `missing_tool`，失敗後另以完整目錄做一次能力診斷；唯一例外是需求整理階段：需求必須用到預測、模型、分群演算法或統計檢定時，直接回覆不支援並列出可改問的內容；schema 只接受這四類，其他需求一律交由規劃判斷。
- 確認前不執行分析步驟；計畫審核對資料狀況有疑慮時（例如分母是否為 0），程式只在本機查來源資料有沒有這種狀況。確認後每步只做程式檢查並保存輸入／輸出摘要、警告與診斷，不呼叫模型；所有步驟完成後才做一次整體結果審核，通過才繪圖及匯出。
- 已完成的舊報告仍可閱讀與下載；舊版待確認計畫不能執行，介面會以原需求建立新版 run 並保留歷史紀錄。

## 示範模式與共用資料限制

以下舊式圖型選擇僅適用於 `DEMO_MODE=true` 的單表示範；正式新分析不會切回此路徑。檔案匯入、單人使用與匯出等資料限制仍共用。

- 支援 UTF-8／Big5 CSV、XLSX、XLS；Excel 可選工作表。單檔 50 MB、單表 20 萬列。
- 匯入後可檢查欄位與缺值，修正型別與分析角色（數值指標、分類、識別碼），保存資料集說明及各欄位的意義、單位與代碼定義。單表支援示範模式；真實 Agent 的可組合工具流程支援多表共同分析。
- 計畫先顯示給使用者；使用者可修改計畫或直接執行。計畫中的待補充問題僅作提醒，不阻擋執行。圖表由 Plotly 產生，不執行模型生成的程式碼。
- 條件比例可計算「各群組符合條件筆數 ÷ 各群組總筆數 × 100%」，例如各性別死亡率。
- 提出「比較欄位間的正負相關性」或「Correlation Matrix」時，會規劃單張熱圖；預設使用所有非識別碼的數值欄位，不因類別角色或取值種類少而排除；亦可指定欄位與資料列篩選。計畫與結果會列出未納入欄位的原因，納入數值類別時會說明編碼的解讀限制。工具兩兩計算 Pearson 相關係數，缺值採成對有效資料，匯出 CSV 為相關矩陣。已辨識為篩選需求卻無法轉換時會報錯；示範模式只解析性別和明確的 `欄位=值` 條件。
- 兩個分組欄位可產生分組或堆疊長條、多序列折線及交叉表熱圖；交叉表 CSV 匯出為矩陣。
- 分布分析支援數值直方圖、按另一欄位分組的箱形圖，以及類別筆數／占比的長條或圓餅圖。數值欄位自身的分布不重複以同一欄位分組；類別分布排除的缺值筆數會列於資料限制。
- 完整資料存於本機 `.data`，模型只接收欄位摘要和工具計算出的必要結果，包括每張輸出表的前 8 列，以及每個數值欄最高與最低的資料列。輸出表若未彙總，這些列可能就是原始資料列。若使用雲端 LLM，這些內容會送至所設定的服務，最終審核未通過的分析也一樣。
- 圖表工具支援折線、長條、散點、直方、箱形、熱圖與圓餅圖。CSV 匯出為圖表資料；PNG 可透過圖表右上角相機按鈕下載；報告可下載 HTML。
- 原型以單機、單人使用為目標，未提供帳號與遠端資料庫連線。
- `GET /api/metrics` 提供各階段平均耗時、模型 token 與回退次數。

## 測試

```bash
uv run pytest
uv run ruff check backend tests
# 列出或執行可組合 DAG 合成評測
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 --list
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 --output eval-results/synthetic-v2

# 混合公開真實資料固定切片的 16 案例評測
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --list
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --output eval-results/synthetic-v3
cd frontend
npm run build
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright install chromium
PLAYWRIGHT_BROWSERS_PATH=.playwright npm run test:e2e
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright test --config playwright.multi.config.ts
```

重新產生 README 的示範模式截圖（自動啟動隔離的示範後端與前端，完成後關閉）：

```bash
node scripts/capture_screenshots.mjs
```

後端測試隔離 SQLite、checkpoint 與匯出檔案；端到端測試資料存於 `.data/e2e`／`.data/e2e-multi`。多表端到端測試使用 `tests.e2e_server` 的模型替身，資料上傳、版本檢查、合併、加總與匯出皆執行真實程式，不連線模型服務。

## API

- `POST /api/datasets`：multipart 上傳；Excel 可附 `sheet`。
- `PATCH /api/datasets/{id}/metadata`：`{"version": 1, "description": "每列一筆訂單", "columns": [{"name": "amount", "description": "含稅金額", "unit": "TWD", "codes": ""}]}`；版本衝突回傳 409，未知欄位回傳 400。
- `POST /api/datasets/{id}/metadata/suggestions`：產生未保存的 AI 草稿；功能關閉／模型不可用回傳 409，建議失敗回傳 502。
- `DELETE /api/datasets/{id}`：封存資料，保留歷史。
- `POST /api/sessions`：JSON `{"dataset_ids": []}` 建立空對話，也可傳多個資料集 ID；保留 `POST /api/sessions?dataset_id=...` 舊用法。
- `GET /api/sessions`：列出歷史對話；`GET /api/sessions/{id}` 回傳目前來源及歷史 runs。
- `DELETE /api/sessions/{id}`：永久刪除沒有進行中分析的對話、runs、trace 與 checkpoints；不刪除資料集。
- `PATCH /api/sessions/{id}/datasets`：`{"dataset_ids": ["..."]}` 替換對話來源；進行中或待確認時回傳 409。
- `POST /api/runs`：以 `session_id`、`text` 建立分析，回傳 run ID。
- `GET /api/runs/{id}/events`：SSE 接收計畫、執行狀態與結果。
- `POST /api/runs/{id}/confirm`：`{"approved": true|false}`。
- `GET /api/runs/{id}/trace`：依事件ID分頁取得模型、編譯、審核、確認及工具紀錄。
- `POST /api/runs/{id}/revise`：`{"instructions": "..."}` 建立修訂計畫，亦接受 `needs_clarification` 的補充內容或 `failed` 計畫的重試；重試會保留原失敗紀錄。
- `GET /api/health`：回傳示範模式、模型後端／模型、模型可用性及多表分析與欄位 AI 建議狀態。

API 文件位於 `http://127.0.0.1:8000/docs`。

## 授權

MIT，見 [LICENSE](LICENSE)。
