# 評測結果快照

`eval-results/` 預設不納入版本控制（見 `.gitignore`），因為每次執行都會產生大量 trace。這裡只保留三次具代表性的執行，作為可檢視的快照；其餘開發期間的執行只存在本機。

| 目錄 | 日期 | 評測集 | Commit | 輪數 | 結果 |
| --- | --- | --- | --- | ---: | --- |
| [synthetic-v1-luna-repeat3](synthetic-v1-luna-repeat3/report.md) | 2026-10-25 | synthetic-v1（10 案例） | `b60d87d` | 3 | 12／30 |
| [synthetic-v1-luna](synthetic-v1-luna/report.md) | 2026-10-26 | synthetic-v1（10 案例） | `b60d87d` | 1 | 10／10 |
| [synthetic-v2_20261028_2](synthetic-v2_20261028_2/report.md) | 2026-10-28 | synthetic-v2（8 案例） | `3384906`＋未提交修改 | 1 | 8／8 |

三次皆使用 Codex SDK 的 `gpt-5.6-luna`，effort 為 `medium`。

## 如何解讀

- **synthetic-v1 的兩次執行記錄的是同一個 commit，結果卻差很多**（3 輪 40% vs. 單輪 100%）。當時 runner 尚未記錄工作目錄是否有未提交修改，因此無法排除第二次執行包含額外修改；但這也說明，單輪結果不足以代表穩定度，評估時應重複執行。
- synthetic-v1 是 v2 DAG 流程（`3384906`）之前的評測集與規劃器；目前的流程以 synthetic-v2／v3 評測。
- synthetic-v2 的 8／8 是開發期間第 4 次執行，而且是在對同一組題目調整之後；前三次為 7／8、5／8、6／8。這反映的是改進方向，不是對未見過題目的準確率。

每個目錄包含 `report.md`（摘要與失敗原因）、`results.json`（逐案例評分）及 `artifacts/`（每個案例的計畫、結果與完整 trace）。評測方法見 [evals/README.md](../evals/README.md)。
