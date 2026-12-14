# Insight Pilot

[![CI](https://github.com/ccweiixiv/insight_pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/ccweiixiv/insight_pilot/actions/workflows/ci.yml)

English | [繁體中文](README.zh-TW.md)

**Let the LLM plan the analysis, but never let it write the code.** You ask a question about your data in plain language. The agent can only answer by composing a DAG from 17 typed analysis tools. The program checks that DAG's structure, types, data lineage and resource limits. You approve the plan, and only then does pandas run it step by step to produce interactive charts and a report.

<img src="docs/images/demo.gif" alt="Recording of the real agent: asked to compare revenue by region across two tables, it first asks which order statuses count as revenue, then shows a plan with the join and tool steps, and after approval runs it and draws a bar chart">

<sub>A real run, not demo mode (gpt-5.6-luna through the Codex SDK; the UI is in Traditional Chinese). Asked to chart revenue by region from orders and customers, the agent first asks which order statuses count as revenue, then plans a filter → join → aggregate DAG. Nothing runs until the plan is approved; the unmatched order is reported, not dropped silently. Model wait time is sped up and labelled. Re-record with `node scripts/record_demo.mjs`.</sub>

## Why

Tools that let an LLM write pandas or SQL directly are convenient. On business data, though, the most dangerous mistakes are **silent**:

- a many-to-many join double-counts amounts and inflates totals
- year-to-date figures are subtracted as if they were single-period values
- an ambiguous date like `03/04/2024` gets parsed one way without asking
- a ratio's denominator is computed after a join or reshape has already multiplied the rows

All of these produce charts that look perfectly normal. Insight Pilot's goal: **every number traces back to an explicit computation step, and when something is ambiguous the system stops and asks instead of guessing.**

## How it works

```mermaid
flowchart LR
    Q["Question + data and<br/>column descriptions"] --> I["Requirements<br/>Agent"]
    I -->|unclear definition| C["Ask the user"]
    C --> I
    I --> P["Compose analysis DAG<br/>Agent · 17 tools"]
    P --> V["Program validation<br/>structure / types / lineage / resources"]
    V -->|fixable, up to 3 rounds| P
    V --> R["Plan review<br/>Agent"]
    R --> H{"User confirms<br/>LangGraph interrupt"}
    H -->|approved| E["Step-by-step execution<br/>pandas, no model calls"]
    E --> F["Result review<br/>Agent"]
    F --> O["Plotly charts / CSV / HTML report"]
```

Full node list, validation rules and persisted records: [docs/langgraph-flow.md](docs/langgraph-flow.md) (Chinese).

## Key design decisions

| Decision | Why | Cost |
| --- | --- | --- |
| **The LLM produces a plan, not code.** A DAG can only use 17 tools such as `filter`, `join`, `aggregate`, `window` and `reshape`. Formulas are typed expression trees; Python, SQL and free-form strings are not accepted. | Plans can be checked statically before anything runs, and there is no arbitrary code execution to secure. | Expressiveness is limited to the tool catalog. Requests the catalog cannot express are reported as unsupported, followed by a separate capability diagnosis, instead of being forced through. |
| **The user confirms before execution; no model calls during execution.** Once confirmed, the DAG is fixed and each step only gets program checks. The model reviews the result once, after all steps finish. | Results are reproducible, cost and latency are bounded, and the plan the user sees is exactly the plan that runs. | One extra human interaction. If an intermediate result is wrong, the plan has to be revised and confirmed again. |
| **Static semantic checks before execution** (`backend/semantics.py`). For every intermediate table it infers column types, nullability, source lineage, units and grouping grain. | Catches mixed units, double counting after fan-out and lost grain before computing anything. | Conditions that depend on data values (such as key uniqueness) still have to be checked at run time. |
| **Ask rather than guess.** Ambiguous dates or business periods and unclear cross-table relationships trigger a clarification question. Many-to-many joins are rejected by default, null keys never match, and unmatched row counts are reported as result limitations. | Turns "wrong but looks right" into "needs more information" or "safely refused". | Vague questions take more rounds of interaction. |
| **Traceable and reproducible end to end.** Each analysis snapshots the dataset version. Changing column descriptions or types invalidates older plans, which must be re-planned. Every model call, token count and tool summary is stored as a trace you can inspect in the UI. | Any result can answer: which data version, which steps, and what the model saw. | Extra SQLite storage and version-check logic. |

Execution has hard limits: at most 48 steps and 12 outputs per plan, 1 million rows per intermediate table. Background work runs on a fixed-size worker pool with timeouts and recovery after restart.

## Tech stack

- **Backend:** Python 3.12, FastAPI, LangGraph (SQLite checkpoints and human-in-the-loop interrupts), LangChain, pandas/pyarrow, Plotly
- **Frontend:** React 19, TypeScript, Vite
- **Models:** any OpenAI-compatible API with tool calling and structured output, or the Codex SDK; plus a demo mode that needs no key
- **Quality:** pytest, ruff, Playwright end-to-end tests, an evaluation runner against real models, CI on GitHub Actions

## Evaluation

`scripts/run_evals.py` runs each case through the production flow (plan → confirm → execute → review). It scores the outcome type (complete / clarify / reject / unsupported), the output contract, the numeric answer and the trace separately. The model under test never sees the expected answers.

| Suite | Contents | Results (gpt-5.6-luna, effort medium, 1 run each) |
| --- | --- | --- |
| [synthetic-v2](evals/fixtures/synthetic-v2/README.md) | 8 edge cases: union, broadcast, YTD to quarter-over-quarter, full join with null keys, binning, reshape, ambiguous dates, duplicate keys | 4 runs during development: 7 → 5 → 6 → 8 of 8 |
| [synthetic-v3](evals/fixtures/synthetic-v3/README.md) | The 8 v2 cases plus 8 slices of public real-world data (UCI, SEC, Taiwanese financial indicators, etc.) | 7 full runs during development: 11 → 14 → 15 → 14 → 15 → 15 → 16 of 16 |
| [heldout-v1](evals/fixtures/heldout-v1/README.md) | 9 new cases written after development and frozen before the first run. Questions state business definitions but never name tools. | **One run, not tuned: 8 of 9.** After fixing the failure: 9 of 9 (no longer held-out) |

These numbers come from **tuning while developing**: the same cases were run repeatedly, mostly on uncommitted work, so they show the direction of improvement, not accuracy on unseen questions. heldout-v1 is the honest number. Its one failure is a real one: asked to compare member tiers when two columns could each be the join key, the agent assumed one instead of asking. It listed the assumption on the plan screen, but not in the final answer. The fix is a check in code, not a prompt change: plan validation now stops and asks when another column matches the join key equally well and nothing the user wrote names the pair. The rerun after that fix (9 of 9) is reported separately and no longer counts as held-out. There is no variance data from repeated runs yet. Method and case design: [evals/README.md](evals/README.md). Tracked run snapshots and how to read them: [eval-results/README.md](eval-results/README.md) (both in Chinese).

## Getting started

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and Node.js 20+.

```bash
cp -n .env.example .env
uv sync --group dev
cd frontend && npm install && cd ..
uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. `DEMO_MODE=true` is the default, so uploads, plan confirmation, charts and exports work without a key.

<table>
  <tr>
    <td width="50%"><img src="docs/images/demo-plan.png" alt="Analysis plan listing the questions to answer and how results will be shown, waiting for the user to confirm before anything runs"></td>
    <td width="50%"><img src="docs/images/demo-result.png" alt="Result: grouped bar chart of monthly revenue by region, with CSV and HTML report downloads"></td>
  </tr>
  <tr>
    <td>① A plan comes first. Nothing runs until you confirm or edit it.</td>
    <td>② After execution: an interactive chart, plus CSV and HTML report downloads.</td>
  </tr>
</table>

<sub>Demo mode, which needs no API key, builds simple plans from column types and keywords: useful for trying the interface, not the agent.</sub>

To use the real agent, set `DEMO_MODE=false` in `.env`, pick a model backend, and **restart the backend** (values in `.env` override environment variables of the same name):

- `LLM_BACKEND=openai` (default): set `OPENAI_API_KEY` and `OPENAI_MODEL`, plus `OPENAI_BASE_URL` if needed. The service must support tool calling and LangChain structured output.
- `LLM_BACKEND=codex`: uses the [Codex Python SDK](https://learn.chatgpt.com/docs/codex-sdk). Run `codex login` first as the same user that runs the backend. `CODEX_MODEL`, `CODEX_REASONING_EFFORT` and `CODEX_TIMEOUT_SECONDS` (default 120) are optional.

Other settings: `AGENT_MAX_WORKERS` (default 2) and `AGENT_RUN_TIMEOUT_SECONDS` (default 300) control the worker pool. `GET /api/health` reports the active backend and model, and `GET /api/metrics` reports per-stage queue and work times. The two backends never fall back to each other.

With Docker and the Codex backend, mount the host's logged-in `~/.codex` into the container read-only. Never copy credentials into the image.

## Using it

1. **Data:** import a CSV or Excel file, then optionally describe the dataset and each column's meaning, unit and code values. Fixing types and roles bumps the dataset version.
2. **Conversation:** start a new conversation and add one or more datasets.
3. **Plan:** ask a question. Cross-table plans show the join keys, join type and cardinality (one-to-one, many-to-one). If a required relationship is unclear, the agent asks before re-planning. Nothing is computed or charted before you confirm.
4. **Result:** after confirmation the DAG runs, the result is reviewed, and you get charts plus CSV and HTML exports.

Multi-table analysis needs `DEMO_MODE=false` and a working model. Sources are kept separate and referenced as `data_<dataset_id>::<column>`; rows are never assumed to be aligned by position.

Limits: UTF-8 or Big5 CSV, XLSX and XLS files; 50 MB per file and 200,000 rows per table. It is a single-user, single-machine prototype with no accounts. Full data stays in the local `.data` folder. The model only receives column summaries and the specific results the tools compute; with a cloud LLM, those summaries are sent to the configured service.

## Tests

```bash
uv run pytest
uv run ruff check backend tests

cd frontend
npm run build
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright install chromium
PLAYWRIGHT_BROWSERS_PATH=.playwright npm run test:e2e
PLAYWRIGHT_BROWSERS_PATH=.playwright npx playwright test --config playwright.multi.config.ts
```

The multi-table e2e suite uses a model stand-in (`tests/e2e_server.py`). Uploads, version checks, joins, aggregation and exports all run the real code, without calling a model service.

Evaluations (need a real model):

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --list
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --output eval-results/synthetic-v3
```

To regenerate the README screenshots (starts an isolated demo backend and frontend, then shuts them down):

```bash
node scripts/capture_screenshots.mjs
```

## API

The main endpoints are below. Interactive docs are at `http://127.0.0.1:8000/docs` when the backend is running.

- `POST /api/datasets`: upload (multipart). `PATCH /api/datasets/{id}/metadata`: save descriptions (409 on version conflict).
- `POST /api/sessions`, `GET /api/sessions/{id}`, `PATCH /api/sessions/{id}/datasets`: conversations and their sources.
- `POST /api/runs`: start an analysis. `GET /api/runs/{id}/events`: server-sent events for plan, progress and results.
- `POST /api/runs/{id}/confirm` with `{"approved": true|false}`. `POST /api/runs/{id}/revise` with `{"instructions": "..."}`.
- `GET /api/runs/{id}/trace`: model, validation, review, confirmation and tool records.

## License

MIT, see [LICENSE](LICENSE).
