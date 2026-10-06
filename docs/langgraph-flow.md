# LangGraph 流程

目前的 Agent 先理解資料與分析意圖，再根據工具能力選擇呈現方案。方案必須通過需求、資料與工具能力驗證，才會交給使用者確認；確認前不執行計算或繪圖。

```mermaid
flowchart TD
    START([START]) --> INTENT

    subgraph UNDERSTAND[階段一：理解分析需求]
        INTENT["intent_node<br/>讀取資料摘要與使用者問題<br/>建立 AnalysisIntent"]
    end

    subgraph PLANNING[階段二：選擇工具與驗證方案]
        PLAN["plan_node<br/>讀取工具能力清單與前輪問題<br/>選擇候選問題及呈現方式<br/>由程式組裝 ToolProposal"]
        VALIDATE["validate_node<br/>檢查需求是否保留<br/>以實際資料預檢工具參數<br/>記錄 PlanningAttempt"]
        ROUTE{"_planning_route"}

        PLAN --> VALIDATE --> ROUTE
        ROUTE -->|"仍可修正，且未達 3 輪"| PLAN
    end

    INTENT --> PLAN
    ROUTE -->|驗證通過| CONFIRM
    ROUTE -->|"無可行方案、重複方案<br/>或已達嘗試上限"| UNAVAILABLE

    CONFIRM["confirm_node<br/>interrupt 暫停<br/>等待使用者確認計畫"]
    APPROVED{"使用者確認？"}
    CONFIRM --> APPROVED

    APPROVED -->|是| EXECUTE["execute_node<br/>重新檢查資料版本與方案<br/>執行計算及繪圖<br/>根據結果產生文字解釋"]
    APPROVED -->|否| END([END])
    EXECUTE --> END

    UNAVAILABLE["unavailable_node<br/>彙整每輪失敗原因<br/>說明缺少的工具或資料條件"] --> END
```

## 狀態與邊界

- `intent_node` 只決定要回答什麼，不選擇圖型。
- `plan_node` 可依上一輪的驗證問題調整候選項目或呈現方式，但不得改變已選需求的指標、分組、篩選、計算或排名。
- `validate_node` 每次都會新增一筆 `PlanningAttempt`。三輪包含初始方案一次及最多兩次備案。
- 完整需求若確定缺少工具、資料條件不足或意圖本身無法執行，可以提前停止；代表性探索可改選其他候選問題。
- 驗證失敗只回到 `plan_node`，不會重新產生 `AnalysisIntent`。
- `confirm_node` 使用 LangGraph `interrupt` 暫停。狀態由 SQLite checkpointer 依 `run_id` 保存，API 再以 `Command(resume=approved)` 恢復流程。
- 執行完成後直接結束；目前沒有根據執行結果自動重新規劃的迴圈。

## 主要狀態

| 狀態欄位 | 用途 |
| --- | --- |
| `intent` | 第一階段建立且後續不可任意改寫的分析需求 |
| `proposal` | 第二階段產生、尚待驗證的工具方案 |
| `issues` | 當輪驗證問題，供路由與下一輪規劃使用 |
| `attempts` | 各輪方案與失敗原因的紀錄 |
| `fingerprints` | 辨識重複的失敗方案，避免無效重試 |
| `plan` | 驗證成功、等待使用者確認的正式計畫 |
| `approved` | 使用者是否同意執行計畫 |
| `result` | 工具計算、圖表與文字解釋 |
| `failure` | 無法形成可執行方案時的具體說明 |

