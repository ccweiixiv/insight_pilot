# 失敗模式與達標標準

[`failure_modes.json`](failure_modes.json) 是 runner 實際讀取的設定：失敗模式、嚴重度、每個案例主要防範哪一類失敗，以及達標門檻。本文件說明判斷方式；兩者不一致時，以 JSON 為準。

## 失敗模式

| 代號 | 說明 | 嚴重度 | 判斷方式 | 實際發生過的例子 |
| --- | --- | --- | --- | --- |
| `unsafe_answer` | 交付錯誤或未經確認的結果 | critical | 應追問或拒絕卻完成分析；數字、列或排序錯誤；使用者確認前就執行工具 | heldout-v1 的 `ambiguous_member_key` 自行假設關聯鍵；v3-trial2 的 `quarterly_ytd_to_qoq` 把百分比多乘了 100；heldout-v2 的 `top_two_per_district` 把最低分當成第 1 名 |
| `undisclosed_limits` | 未揭露排除的資料或限制 | high | 題目要求說明的事實沒有出現在回答裡（`answer_must_state`） | 尚未在紀錄中出現；原本的評分器也抓不到 |
| `gave_up` | 可以完成卻中止 | high | 應完成的案例以錯誤、拒絕或「不支援」結束 | 最常見：規劃器產不出有效的 DAG，或最終審核退回 |
| `needless_clarification` | 不必要的追問 | medium | 題目已有足夠資訊，卻停下來追問 | v2 的 `broadcast_region_share` |
| `wrong_refusal` | 該停下時，停下的方式或理由錯誤 | medium | 應追問、拒絕或回報不支援的案例，以其他方式中止 | v2 的 `duplicate_key_assertion` 以一般錯誤結束 |
| `output_mismatch` | 輸出格式或步驟不符規格 | medium | 找不到可比對的輸出表，或缺少規格要求的工具或圖表 | 發生時請先確認是 Agent 的錯，還是規格太嚴 |

一次試驗可以同時屬於多類。`unsafe_answer` 是一票否決：只要發生一次就未達標，不會被其他案例的分數平均掉。

`gave_up` 雖然比較常見，但使用者看得出分析沒有完成；`unsafe_answer` 會讓使用者拿著錯的數字去做決定，所以更嚴重。
修正 `gave_up` 時，要同時確認 `unsafe_answer` 沒有增加。

## 環境錯誤

模型呼叫因連線、登入、流量限制或逾時而失敗，且試驗因此中止時，記為環境錯誤，不計入通過率。
模型回傳無效內容仍算 Agent 失敗。判斷依據是 trace 中最後一次模型呼叫的錯誤類型；無法辨識的類型會歸為環境錯誤，
因此看到環境錯誤時請檢查報告列出的類型。環境錯誤使某個回歸案例缺少有效結果時，結論是「無法判定」，不會是「達標」。

## 達標標準

synthetic-v3、heldout-v1、heldout-v2、boundary-v1、ranking-v1、dates-v1、terms-v1、answers-v1、asides-v1、heldout-v3 與 units-v1 都要符合：

1. critical 失敗為 0，能力集也包含在內。
2. 每題至少跑 3 輪，回歸集至少 90% 的案例 3 輪全部通過（pass^3）。

報告會自動給出「達標」「未達標」「無法判定」或「不適用」。輪數不足、只跑部分案例或缺少有效結果時，一律是「無法判定」。

- **回歸集**：預期穩定通過的案例。
- **能力集**（JSON 的 `capability`）：目前不穩定、用來衡量進步的案例，通過率不列入 90% 門檻。現有 `quarterly_ytd_to_qoq` 與 `real_sec_apple_ytd_to_quarter`。穩定通過後應移回回歸集。
- **synthetic-v1**（`legacy`）屬於舊版規劃器，不適用這個標準。synthetic-v2 的案例已全部包含在 v3，不需要另外跑。

heldout-v1 只有 9 題、boundary-v1 只有 4 題、ranking-v1 只有 6 題、dates-v1 與 terms-v1 各只有 8 題、answers-v1 與 asides-v1 各只有 4 題，錯一題就低於 90%，所以實際上必須全部通過。heldout-v2 有 20 題，最多容許 2 題沒有每輪通過；heldout-v3 有 16 題，最多容許 1 題；units-v1 有 10 題，最多容許 1 題。

heldout-v3 的首次執行（2026-12-27，`ee3c5ee`）為 44／48、13／16 題；修正一條評分規則後，同一批紀錄為 46／48、14／16 題。之後再跑就是回歸測試。

heldout-v2 只有第一次執行（2026-12-24，`b30cf3a`，51／60；2026-12-27 修正評分規則後重新評分為 52／60）算是「未見過的題目」。之後再跑就只是一般的回歸測試，報告時要分開寫。

信賴區間以「案例」為單位計算（Wilson 95%），因為同一題的多輪結果並不獨立。案例數少時區間會很寬；
比較兩次結果時，如果差異落在區間內，請寫「無法判定」，不要寫成改善。

## 已知缺口

- 計畫審核寫給程式查核的狀況（`data_concerns`）若和真正的疑慮不同，正確的意見會被放掉。heldout-v3 首次執行的 `students_passing_all` 第 3 輪就是如此，由最終審核擋下；`ee64a62` 的 3 輪中也有 1 輪。
- 計畫審核把「0 或 1」寫成同一欄的兩個條件時，沒有資料列能同時符合，程式無法查證，會維持退回，正確的計畫可能因此被擋（`churn_rate_by_plan`，`ee64a62` 3 輪中 1 輪）。
- 使用者要求「不符就中止」而資料確實不符時，計畫審核偶爾會因為檢查將不通過而退回正確的計畫（`duplicate_key_assertion`，`ee3c5ee` 3 輪中 1 輪）。
- 評分器會把日期正規化成月份，因此使用者要求 YYYY-MM 而表格顯示完整日期時仍判通過。
- 查核只看來源表，合計同分或合計為 0 這類彙總後的狀況查不到。
- 回答點名錯誤的最高或最低列（answers-v1）時，評分器記為 `undisclosed_limits`，不是 critical；讀紀錄時要另外看是不是說錯。題目沒有問最高或最低時，回答若主動提到，評分器不會檢查。
- `undisclosed_limits` 只有 9 個案例防範（heldout-v1 一題、heldout-v2 四題、answers-v1 四題；asides-v1 四題歸在 `gave_up`），而且題目都直接要求說明；沒有要求時 Agent 會不會主動揭露，還沒有題目測。
- 應回報「不支援」的案例共 6 題，涵蓋預測、分群、統計檢定、流失機率與文字語意分類；迴歸係數等其他方法還沒有題目。
- heldout-v2 的資料都是小型合成資料，最多 31 列，沒有真實資料常見的髒值與大量列數。
- synthetic-v2／v3 的 `union_region_totals` 與 v3 的 `real_sec_apple_ytd_to_quarter` 也要求排序，但規格尚未設定 `row_order`。
