# Insight Pilot

先在資料管理保存資料與欄位說明，再建立獨立對話選取資料分析，確認計畫後產生互動圖表的本機工作台。後端使用 FastAPI、LangChain、LangGraph、pandas 與 Plotly；前端使用 React、TypeScript 與 Vite。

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

後端啟動時會自動讀取專案根目錄的 `.env`，其中設定優先於啟動程序繼承的同名環境變數。要啟用真實 Agent，把 `DEMO_MODE` 改為 `false`，再選擇以下模型後端，然後**重新啟動後端**：

- `LLM_BACKEND=openai`（預設）：填入 `OPENAI_API_KEY`、`OPENAI_MODEL`，必要時設定 `OPENAI_BASE_URL`。服務須支援工具呼叫與 LangChain 結構化輸出。
- `LLM_BACKEND=codex`：使用 [Codex Python SDK](https://learn.chatgpt.com/docs/codex-sdk)，先在啟動後端的同一個使用者環境執行 `codex login`。`CODEX_MODEL` 可留空以使用 Codex 設定的預設模型；`CODEX_REASONING_EFFORT` 可留空沿用模型預設，或設為 `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`、`ultra`；`CODEX_TIMEOUT_SECONDS` 預設為 120 秒。Codex 僅負責結構化規劃與文字生成，不會接管分析工具或在不同呼叫間保留 thread。

兩種後端不會自動互相備援。前端會定期重新查詢模式；`GET /api/health` 會回傳目前的 `llm_backend`、`llm_model`、`llm_effort`、`llm_configured` 與不含認證資訊的 `llm_error`。若設定 `JEV_ENABLED=true` 和 `TYPESAFE_API_KEY`，會嘗試用 TypeSafe Jev 在候選圖型間做選擇；它不可用時自動使用 LLM 規劃的圖型。

Docker 使用 Codex SDK 時，容器必須以唯讀方式取得已登入的 Codex 認證目錄，例如將主機的 `~/.codex` 掛載至容器執行使用者的 `~/.codex`。不要把認證檔複製進映像；API 模式則繼續以環境變數提供金鑰。

## 資料管理與分析對話

1. 在「資料管理」匯入 CSV 或 Excel。上傳後停留在編輯頁，補充資料集說明及欄位意義、單位、代碼定義，再按「保存說明」。說明可留空；修改型別或角色不會清除已保存說明。
2. 到「分析對話」建立新對話，按「選擇資料」搜尋、預覽並加入一份或多份資料。新對話可先不選資料，但送出問題前須至少加入一份。
3. 提問後先確認來源與計畫。跨表計畫會列出合併欄位、方式及一對一／多對一關係；必要關聯不明時會請你補充，再重新規劃。確認前不計算或繪圖。
4. 沒有進行中或待確認計畫時，可增減對話資料；修改只影響後續分析。不同對話可重複使用同一份資料，歷史對話可從列表恢復。

多表分析需要 `DEMO_MODE=false`、`COMPOSABLE_TOOLS=true` 與可用模型。工具按獨立來源處理資料，來源代號為 `data_<dataset_id>`，多表欄位引用為 `data_<dataset_id>::<column>`；不依資料列位置假定兩表已對齊。`join` 可使用共同 `on`，或不同欄名的 `left_on`／`right_on`；只支援 left／inner 與 one-to-one／many-to-one。關聯依據必須明確提及左右鍵，單獨的唯一性描述或相似樣本不足以推定關聯；確認前會以非空鍵檢查宣告的基數。空關聯鍵不匹配，未匹配列數列於限制。

欄位說明的 AI 建議由 `COLUMN_AI_SUGGESTIONS_ENABLED=false` 控制。改為 `true` 並重新啟動後端後，若真實模型已設定，介面會顯示「產生 AI 建議」。建議僅使用欄位摘要與最多三個樣本值，先顯示草稿，由使用者勾選套用、修正並保存；不會自動覆蓋定義。AI 不可用時仍能手動編輯。

每次分析保存資料来源、版本及說明快照。修改說明、型別或角色會遞增版本；舊計畫執行前若版本不符，須重新規劃。已完成的結果與報告保留原來源。資料的「封存」會從資料庫可選清單移除，但保留資料檔案、歷史對話及匯出；對話含已封存來源時，須先從對話移除才能再提問。進行中或待確認計畫使用的資料不能封存。

啟動時會自動將既有單表對話遷移至多來源關聯表，並保留舊計畫。型別修改使用新的 parquet 檔案，避免同時執行的分析讀到混合版本；舊檔案目前保留，不會自動回收。原型仍以單機、單人使用為目標。

## 可組合工具與逐步確認

真實 Agent 預設使用 `COMPOSABLE_TOOLS=true` 與 `ANALYTICAL_CONTRACTS_ENABLED=true`。單表與多表共用「需求契約 → 需求審核 → 編譯 → 契約、結構、型別、來源血緣與資源檢查 → 使用者確認 → 執行」流程。

- 分析契約記錄原文依據、來源、事件、數值條件、分組、母體限制、分母、缺值政策及必要的分箱。來源與欄位引用由本次資料動態限制有效值。原始問題與修改紀錄以獨立欄位傳入；重新規劃、合併圖表等操作要求不當作分析目標。
- 通用操作包括 `aggregate`、`event_rate`、`distribution`、`conditional_distribution`、`relationship`、`correlation`。由程式編譯成受限制的 dataframe 步驟，模型不手寫圖表座標或猜測中間欄名。相同計算會共用步驟與證據輸出；沒有特定資料集的失敗模式分支。
- 事件率各自以二元事件的有效原始觀測數作分母。未知事件不當成零；全母體分母只有事件無缺值時才可使用。條件分布預設比較正例與負例，輸出有效數、平均、標準差、四分位數與範圍。分布圖的鬚線顯示最小／最大值，不顯示逐筆離群點。
- 不同單位使用獨立分面；相關矩陣的列、欄與數值角色由編譯器綁定。數值區間可指定固定邊界或分位數數量，實際邊界記於執行限制。缺少必要事件定義或表間關聯時回傳 `needs_clarification`。
- 分組欄位缺值預設排除；只有使用者明確要求保留未知／缺失分組並留下原文依據時，契約才會保留空分組。左合併的未匹配筆數由 join 執行紀錄直接回報，不另建可能重複計數的分析需求。
- 需求錯誤回到契約解析，最多三次。compiler v1 產生的工作流通過確定性的契約、結構、型別、來源血緣、統計語意與資源檢查後即進入使用者確認，不再交給另一個模型否決或改寫呈現；使用者明確指定的相容圖型直接由契約編譯。編譯器或工具接線錯誤停止並記錄，不重複要求模型改寫正確需求。未支援的必要方法不降級冒充。
- 確認前只做結構、型別、資料來源脈絡與統計定義檢查，不執行分析或匯出。使用者確認後再次核對全部來源版本與契約編譯結果，逐步計算並審核，最後審核通過才繪圖、匯出與產生文字說明。
- 工具包括 `filter`、`select`、`group_count`、`aggregate`、`melt`、`join`、`arithmetic`、`fill_null`、`sort`、`limit`、`date_bucket`、`correlation`、`shift`、`broadcast`，以及 `numeric_bucket`、`distribution`、`drop_null`、`rename`、`check_data`。工具無法執行模型生成的 Python、SQL 或任意程式。
- 計畫最多24步、12個證據輸出；圖表數量與需求數量分離，相同證據可回答多個問題。單張中間表最多100萬列／400萬儲存格，保留的表合計最多1,200萬儲存格，圖表輸入最多5,000列；分布圖最多24個面板。合併僅接受一對一／多對一，空鍵不匹配。
- `planning_report` 保存各次契約草稿、審核、診斷與正式計畫；`execution_report` 保存每步結果摘要與審核。每個 run 的 `agent_events` 保存有順序、父事件、UTC時間及耗時的流程事件，包含模型請求、結構化回應、token、編譯schema、路由、確認、工具摘要與例外。紀錄不包含API金鑰、完整中間資料表或模型內部思考；大內容會明確截斷。資料摘要與欄位說明仍會保存在本機紀錄內。
- 介面每個分析的「Agent 流程紀錄」可展開查看並在重載後恢復。`GET /api/runs/{id}/trace?after_id=0&limit=100` 按事件ID分頁，最大200筆。歷史run沒有事件時顯示空清單；既有資料庫自動增加事件表。
- Agent 語意審核依摘要與契約檢查，不保證需求理解正確。中間表只在記憶體中，流程紀錄不提供程序中斷後的逐步續跑，也不會在執行後自行更改已批准計畫。

`ANALYTICAL_CONTRACTS_ENABLED=false` 保留舊的模型工具計畫流程供歷史相容性檢查。`COMPOSABLE_TOOLS=false` 或 `DEMO_MODE=true` 使用既有單表圖型選擇流程；多表仍須啟用真實Agent與可組合工具。修改設定後須重啟後端。

## 既有圖型選擇流程與共用資料限制

以下兩階段 `ToolSelection`、每項需求一張圖與原有備案限制適用於示範模式及 `COMPOSABLE_TOOLS=false`。檔案匯入、單人使用與匯出等資料限制仍共用。

- 真實 Agent 分兩階段：先根據使用者意圖、欄位角色、缺值、數值範圍／中位數與日期範圍產生 `AnalysisIntent`；再讀取工具能力清單，產生圖表方案。第一階段不選圖型，僅保留使用者明確指定的呈現要求。
- 第二階段模型只輸出 `ToolSelection`：候選問題 ID、圖型與呈現說明。程式從已確定的需求組裝欄位、分組、篩選、計算、時間粒度與排名，模型不能重新填寫這些參數；避免圓餅圖欄位位置填錯或自行加入 Top N 限制。
- 未指定範圍與方法的「欄位之間正／負相關性」固定為一項 Pearson 相關需求，預設納入所有非識別碼的數值欄位（包括計數、二元與數值類別）；模型自行添加的 Spearman 延伸分析不會變成必要條件。明確指定的相關方法、欄位與篩選仍須保留。
- `AnalysisIntent.selection_mode` 區分完整需求（`all`）與開放探索（`representative`）。「有哪些值得注意的分布」可提出多項候選問題，後續模型根據數值摘要、類別計數與工具能力選擇最多三項並說明取捨；計畫與結果會列出尚未分析的候選。使用者點名欄位、指定篩選、要求全部或修改既有需求時保守採完整需求，不會自行刪除項目。
- 程式驗證方案是否保留選中需求的指標、分組、篩選、計算與排名，並以實際資料預檢。未通過時將原因與先前方案交回模型，最多 **初始方案一次＋兩次備案**。探索方案中的候選若無工具支援或資料不足，可改選其他候選；完整需求確定無法完成、重複方案或沒有新備案時可提前停止。
- 目前備案可調整未指定的呈現方式，開放探索也可調整候選問題的選擇，每項選中需求對應一張圖；不會自動改變選中需求的分析意義，也尚未支援將同一需求拆成多個工具呼叫。確定缺少的計算／呈現能力會具體回報；僅嘗試耗盡不會被說成缺少工具。
- 驗證成功才顯示確認計畫；使用者確認前不繪圖、不匯出。規劃嘗試紀錄存於 run 的 `planning_report`，成功計畫也包含 `intent` 與 `attempts`。既有歷史計畫仍可讀取。這是有限的規劃回饋流程，執行後不會自行重新分析。

- 支援 UTF-8／Big5 CSV、XLSX、XLS；Excel 可選工作表。單檔 50 MB、單表 20 萬列。
- 匯入後可檢查欄位與缺值，修正型別與分析角色（數值指標、分類、識別碼），保存資料集說明及各欄位的意義、單位與代碼定義。單表支援示範模式；真實 Agent 的可組合工具流程支援多表共同分析。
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
PLAYWRIGHT_BROWSERS_PATH=.playwright npm run test:e2e
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright test --config playwright.multi.config.ts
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
