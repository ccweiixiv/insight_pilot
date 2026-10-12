# LangGraph 流程

## 可組合工具流程（真實 Agent 預設）

```mermaid
flowchart TD
    I[理解需求] --> P[Agent 組合工具步驟與依賴]
    P --> V[結構檢查及 Agent 計畫審核]
    V -->|未通過且少於三輪| P
    V -->|通過| H[interrupt 等待人工確認]
    V -->|嘗試耗盡| F[回報未找到可執行方案]
    H -->|同意| T[執行下一個小工具]
    H -->|取消| E[結束]
    T --> R[Agent 審核中間結果摘要]
    R -->|通過且有下一步| T
    R -->|所有工具完成| A[Agent 最終輸出審核]
    A -->|通過| O[繪圖、匯出、解釋]
    A -->|拒絕或審核失敗| S
    T -->|工具失敗| S[停止並保留執行紀錄]
    R -->|拒絕或審核失敗| S
    S --> N[提交修正需求，重新規劃與人工確認]
```

`ToolWorkflow.steps` 的 `inputs` 引用 `source` 或前面的步驟 ID；`outputs` 將中間表連到圖表，一個輸出可以涵蓋多項 `requirement_ids`。工具清單及參數模型在 `backend/workflow.py`。規劃階段不計算中間表；合法 schema 與語意審核都通過後才要求使用者確認。

小工具迴圈位於 LangGraph 的 `execute` 節點內。每步狀態寫入 run 的 `execution_report`，但中間表只存在本次執行的記憶體中；目前沒有每步重啟續跑或自動更改已批准方案。計畫審核與逐步審核都會額外呼叫模型，摘要檢查不是形式化正確性證明。

審核分成 `before_confirmation`（計畫設計）、`after_step`（當前工具的局部結果）與 `after_workflow`（最終輸出）。中間步驟審核會收到已完成及待執行步驟清單、輸入與輸出摘要；尚未執行後續合併或比例計算不是停止理由。最終審核在所有工具完成後、繪圖與匯出前執行，並獨立記錄於 `execution_report`。

## 舊版流程（示範模式或 COMPOSABLE_TOOLS=false）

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
