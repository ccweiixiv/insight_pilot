# 評測結果快照

`eval-results/` 預設不納入版本控制（見 `.gitignore`），因為每次執行都會產生大量 trace。這裡只保留三次具代表性的執行，作為可檢視的快照；其餘開發期間的執行只存在本機。

| 目錄 | 日期 | 評測集 | Commit | 輪數 | 結果 |
| --- | --- | --- | --- | ---: | --- |
| [synthetic-v1-luna-repeat3](synthetic-v1-luna-repeat3/report.md) | 2026-10-25 | synthetic-v1（10 案例） | `b60d87d` | 3 | 12／30 |
| [synthetic-v1-luna](synthetic-v1-luna/report.md) | 2026-10-26 | synthetic-v1（10 案例） | `b60d87d` | 1 | 10／10 |
| [synthetic-v2_20261028_2](synthetic-v2_20261028_2/report.md) | 2026-10-28 | synthetic-v2（8 案例） | `3384906`＋未提交修改 | 1 | 8／8 |
| [heldout-v1](heldout-v1/report.md) | 2026-12-14 | heldout-v1（9 案例） | `869f42b`（乾淨工作目錄） | 1 | 8／9 |
| [heldout-v1-after-join-check](heldout-v1-after-join-check/report.md) | 2026-12-14 | heldout-v1（修正後重跑，**已非 held-out**） | `cac2f71`（乾淨工作目錄） | 1 | 9／9 |

全部使用 Codex SDK 的 `gpt-5.6-luna`，effort 為 `medium`。

## 如何解讀

- **synthetic-v1 的兩次執行記錄的是同一個 commit，結果卻差很多**（3 輪 40% vs. 單輪 100%）。當時 runner 尚未記錄工作目錄是否有未提交修改，因此無法排除第二次執行包含額外修改；但這也說明，單輪結果不足以代表穩定度，評估時應重複執行。
- synthetic-v1 是 v2 DAG 流程（`3384906`）之前的評測集與規劃器；目前的流程以 synthetic-v2／v3 評測。
- synthetic-v2 的 8／8 是開發期間第 4 次執行，而且是在對同一組題目調整之後；前三次為 7／8、5／8、6／8。這反映的是改進方向，不是對未見過題目的準確率。

- **這些快照中，heldout-v1 是唯一未針對題目調整的結果**（後來的 heldout-v2 首次執行見專案 README，完整紀錄沒有放進 repo）：案例在首次執行前 commit（`869f42b`），執行時工作目錄乾淨，之後不再為了這組題目修改產品或案例。唯一失敗的 `ambiguous_member_key`：`buyer_code` 同時能對應 `member_id` 與 `referral_code`，兩者算出的各等級金額不同；Agent 自行假設對應 `member_id` 並完成分析，假設只列在計畫確認畫面的「分析假設」，最終回答與限制都沒有提到。
- **修正後重跑（`heldout-v1-after-join-check`）不再是 held-out 分數**：修正是看了上面的失敗才做的。修正方式不是調整 prompt，而是在計畫驗證加入程式檢查（`backend/join_keys.py`）：若另一表有其他非數值指標、唯一性相同的欄位對關聯鍵的覆蓋率不低於所選欄位，且使用者的問題或資料說明沒有在同一段文字中指明這組對應，就停下來追問。重跑時模型仍自行選了 `member_id`，是這個檢查攔下並追問；在 14 個過去含 join 的評測計畫上重放，只有這一個案例觸發。要重新取得未調整的分數，需要另寫 heldout-v2。
- `cost_with_duplicate_prices` 以 clarify 通過（可接受 reject 或 clarify）：Agent 發現 P2 有兩個成本並詢問採用哪一個。
- `forecast_unsupported` 雖然以 unsupported 通過，理由卻只對一半：Agent 回報缺少的是「建立 2025-07 至 09 目標月份列」的能力，表示它原本打算把單一歷史統計值廣播到未來月份充當預測，而不是指出工具目錄沒有預測模型。此案例能被判為 unsupported，也依賴同一 commit 對 runner 的修正（v2 的 `missing_tool` 記在 issue 的 `kind`）。

- **heldout-v1 的評分規則在執行後加嚴過**：題目、資料與答案都沒有變，但原本的規則會放過月份錯誤、前三名順序顛倒，以及沒有說明未匹配筆數的回答。用新規則重新評分，兩次執行的結果不變（8／9、9／9）。目錄內的 `report.md` 與 `results.json` 保留當時的原始紀錄，因此沒有新增的「說明」分數。

每個目錄包含 `report.md`（摘要與失敗原因）、`results.json`（逐案例評分）及 `artifacts/`（每個案例的計畫、結果與完整 trace）。評測方法見 [evals/README.md](../evals/README.md)。
