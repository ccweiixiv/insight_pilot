# Insight Pilot

先理解分析需求，再選擇計算與繪圖工具，確認計畫後產生互動圖表的本機工作台。後端使用 FastAPI、LangChain、LangGraph、pandas 與 Plotly；前端使用 React、TypeScript 與 Vite。

[查看目前的 LangGraph 流程圖](docs/langgraph-flow.md)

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

後端啟動時會自動讀取專案根目錄的 `.env`，其中設定優先於啟動程序繼承的同名環境變數。要啟用真實 Agent，把 `DEMO_MODE` 改為 `false`，填入 `OPENAI_API_KEY`、`OPENAI_MODEL`，必要時設定 `OPENAI_BASE_URL`，然後**重新啟動後端**。前端會定期重新查詢模式；`GET /api/health` 可檢查後端目前模式與是否已設定模型金鑰。服務須支援工具呼叫與 LangChain 結構化輸出。若設定 `JEV_ENABLED=true` 和 `TYPESAFE_API_KEY`，會嘗試用 TypeSafe Jev 在候選圖型間做選擇；它不可用時自動使用 LLM 規劃的圖型。

## 資料與限制

- 真實 Agent 分兩階段：先根據使用者意圖、欄位角色、缺值、數值範圍／中位數與日期範圍產生 `AnalysisIntent`；再讀取工具能力清單，產生圖表方案。第一階段不選圖型，僅保留使用者明確指定的呈現要求。
- 第二階段模型只輸出 `ToolSelection`：候選問題 ID、圖型與呈現說明。程式從已確定的需求組裝欄位、分組、篩選、計算、時間粒度與排名，模型不能重新填寫這些參數；避免圓餅圖欄位位置填錯或自行加入 Top N 限制。
- 未指定範圍與方法的「欄位之間正／負相關性」固定為一項 Pearson 相關需求，預設納入所有非識別碼的數值欄位（包括計數、二元與數值類別）；模型自行添加的 Spearman 延伸分析不會變成必要條件。明確指定的相關方法、欄位與篩選仍須保留。
- `AnalysisIntent.selection_mode` 區分完整需求（`all`）與開放探索（`representative`）。「有哪些值得注意的分布」可提出多項候選問題，後續模型根據數值摘要、類別計數與工具能力選擇最多三項並說明取捨；計畫與結果會列出尚未分析的候選。使用者點名欄位、指定篩選、要求全部或修改既有需求時保守採完整需求，不會自行刪除項目。
- 程式驗證方案是否保留選中需求的指標、分組、篩選、計算與排名，並以實際資料預檢。未通過時將原因與先前方案交回模型，最多 **初始方案一次＋兩次備案**。探索方案中的候選若無工具支援或資料不足，可改選其他候選；完整需求確定無法完成、重複方案或沒有新備案時可提前停止。
- 目前備案可調整未指定的呈現方式，開放探索也可調整候選問題的選擇，每項選中需求對應一張圖；不會自動改變選中需求的分析意義，也尚未支援將同一需求拆成多個工具呼叫。確定缺少的計算／呈現能力會具體回報；僅嘗試耗盡不會被說成缺少工具。
- 驗證成功才顯示確認計畫；使用者確認前不繪圖、不匯出。規劃嘗試紀錄存於 run 的 `planning_report`，成功計畫也包含 `intent` 與 `attempts`。既有歷史計畫仍可讀取。這是有限的規劃回饋流程，執行後不會自行重新分析。

- 支援 UTF-8／Big5 CSV、XLSX、XLS；Excel 可選工作表。單檔 50 MB、單表 20 萬列。
- 匯入後可檢查欄位與缺值，修正型別與分析角色（數值指標、分類、識別碼）。一次分析一張表。
- 計畫先顯示給使用者；使用者可修改計畫或直接執行。計畫中的待補充問題僅作提醒，不阻擋執行。圖表由 Plotly 產生，不執行模型生成的程式碼。
- 條件比例可計算「各群組符合條件筆數 ÷ 各群組總筆數 × 100%」，例如各性別死亡率。
- 提出「比較欄位間的正負相關性」或「Correlation Matrix」時，會規劃單張熱圖；預設使用所有非識別碼的數值欄位，不因類別角色或取值種類少而排除；亦可指定欄位與資料列篩選。計畫與結果會列出未納入欄位的原因，納入數值類別時會說明編碼的解讀限制。工具兩兩計算 Pearson 相關係數，缺值採成對有效資料，匯出 CSV 為相關矩陣。已辨識為篩選需求卻無法轉換時會報錯；示範模式只解析性別和明確的 `欄位=值` 條件。
- 兩個分組欄位可產生分組或堆疊長條、多序列折線及交叉表熱圖；交叉表 CSV 匯出為矩陣。
- 分布分析支援數值直方圖、按另一欄位分組的箱形圖，以及類別筆數／占比的長條或圓餅圖。數值欄位自身的分布不重複以同一欄位分組；類別分布排除的缺值筆數會列於資料限制。
- 完整資料存於本機 `.data`，模型只接收欄位摘要和工具計算出的必要結果。若使用雲端 LLM／Jev，這些摘要會送至所設定的服務。
- 圖表工具支援折線、長條、散點、直方、箱形、熱圖與圓餅圖。CSV 匯出為圖表資料；PNG 可透過圖表右上角相機按鈕下載；報告可下載 HTML。
- 原型以單機、單人使用為目標，未提供帳號與遠端資料庫連線。
- `GET /api/metrics` 提供各階段平均耗時、模型 token 與回退次數；`scripts/benchmark_routing.py` 可在同一資料集上比較啟用／停用 Jev 的計畫延遲與圖型結果。

## 測試

```bash
uv run pytest
uv run ruff check backend tests
cd frontend
npm run build
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright install chromium
npm run test:e2e
```

## API

- `POST /api/datasets`：multipart 上傳；Excel 可附 `sheet`。
- `POST /api/sessions?dataset_id=...`：建立對話。
- `POST /api/runs`：以 `session_id`、`text` 建立分析，回傳 run ID。
- `GET /api/runs/{id}/events`：SSE 接收計畫、執行狀態與結果。
- `POST /api/runs/{id}/confirm`：`{"approved": true|false}`。
- `POST /api/runs/{id}/revise`：`{"instructions": "..."}` 建立修訂計畫。

API 文件位於 `http://127.0.0.1:8000/docs`。
