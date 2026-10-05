# Insight Pilot

以自然語言規劃資料分析、確認計畫後產生互動圖表的本機工作台。後端使用 FastAPI、LangChain、LangGraph、pandas 與 Plotly；前端使用 React、TypeScript 與 Vite。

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

- 支援 UTF-8／Big5 CSV、XLSX、XLS；Excel 可選工作表。單檔 50 MB、單表 20 萬列。
- 匯入後可檢查欄位與缺值，修正型別與分析角色（數值指標、分類、識別碼）。一次分析一張表。
- 計畫先顯示給使用者；使用者可修改計畫或直接執行。計畫中的待補充問題僅作提醒，不阻擋執行。圖表由 Plotly 產生，不執行模型生成的程式碼。
- 條件比例可計算「各群組符合條件筆數 ÷ 各群組總筆數 × 100%」，例如各性別死亡率。
- 提出「比較欄位間的正負相關性」或「Correlation Matrix」時，會規劃單張熱圖；預設使用數值指標角色的欄位，並可指定數值欄位與資料列篩選。工具兩兩計算 Pearson 相關係數，缺值採成對有效資料，匯出 CSV 為相關矩陣。已辨識為篩選需求卻無法轉換時會報錯；示範模式只解析性別和明確的 `欄位=值` 條件。
- 兩個分組欄位可產生分組或堆疊長條、多序列折線及交叉表熱圖；交叉表 CSV 匯出為矩陣。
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
