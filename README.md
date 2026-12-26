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

### Unseen questions: heldout-v2 (3 runs per case)

2026-12-24, commit `b30cf3a` (clean working tree), gpt-5.6-luna through the Codex SDK, effort medium. [heldout-v2](evals/fixtures/heldout-v2/README.md) has 20 new cases that were committed before any model saw them. This is their first run.

| Runs passed | Cases passing all 3 runs (95% interval) | Verdict |
| ---: | ---: | --- |
| 51 of 60 | 16 of 20 (58%–92%) | **Not met** |

The 9 failed runs come from 4 cases:

- **Wrong result delivered, 3 runs.** Asked for the top 2 players in each district, the agent returned the bottom 2 in all three runs. The `window` tool always sorts ascending and ignores an earlier descending sort, its description does not say so, and both model reviews approved the plan. The written answer did point out that the ranking looked inconsistent.
- **Stopped although the task was possible, 5 runs.** Twice the planner found no accepted way to state how many rows were excluded. Three times the final review turned down a correct calculation: twice because it is not shown row-level values, once over the month format.
- **Correct answer that the grader could not read, 1 run.** The agent added a second table with the same columns. The rule was fixed before the run, so it counts as a failure; the case failed its other two runs anyway.

All 9 runs that asked for an unsupported method were refused correctly, all 9 that had to ask or stop did so, and no run asked a needless question. The cases lean towards known weak spots, so this is not an estimate for everyday questions either. From now on heldout-v2 is a regression suite.

**Fixed since then:** commit `dc556ce` lets `window` state its sort direction. On [ranking-v1](evals/fixtures/ranking-v1/README.md), 6 new cases written before the fix, wrong rankings went from 5 of 18 runs to none, and runs passed from 11 to 15. The suite still misses its bar (4 of 6 cases pass all 3 runs), because the plan review asked about ties that do not occur in the data.

Commit `18104c4` stops an upload from guessing the day and month order. Text becomes a date only when one reading fits every value; otherwise the original text is kept. On [dates-v1](evals/fixtures/dates-v1/README.md), 8 new cases written before the fix, runs that misread the dates or guessed an unknown order went from 14 of 24 to none, and runs passed from 1 to 13. The suite still missed its bar at that commit (3 of 8 cases pass all 3 runs), mostly because no tool could write a date as `YYYY-MM` text, so the final review rejected correct totals. Commit `be34ed4` lets `cast` do that, and dates-v1 now meets its bar: 24 of 24 runs, 8 of 8 cases. These numbers come from the same 8 cases used to develop the fixes. Files uploaded before `18104c4` keep their old dates and must be uploaded again.

### Regression suites (3 runs per case)

2026-12-26, commit `2f542ea` (clean working tree), gpt-5.6-luna through the Codex SDK, effort medium. A suite meets the bar when no run delivers a wrong or unconfirmed result and at least 90% of its regression cases pass all three runs (details in [evals/failure_modes.md](evals/failure_modes.md), in Chinese).

| Suite | Contents | Runs passed | Cases passing all 3 runs (95% interval) | Verdict |
| --- | --- | ---: | ---: | --- |
| [dates-v1](evals/fixtures/dates-v1/README.md) | 8 cases on dates written as text in an upload | 24 of 24 | 8 of 8 (68%–100%) | Met |
| [heldout-v1](evals/fixtures/heldout-v1/README.md) | 9 cases. Questions state business definitions but never name tools. | 26 of 27 | 8 of 9 (56%–98%) | **Not met** |
| [synthetic-v3](evals/fixtures/synthetic-v3/README.md) | 8 edge cases (union, broadcast, YTD to quarter-over-quarter, full join with null keys, binning, reshape, ambiguous dates, duplicate keys) plus 8 slices of public real-world data (UCI, SEC, Taiwanese financial indicators, etc.) | 45 of 48 | 13 of 16 (57%–93%) | **Not met** (12 of 14 regression cases; the other 2 are known to be unstable and do not count toward the bar) |
| [heldout-v2](evals/fixtures/heldout-v2/README.md) | 20 cases, no longer unseen | 53 of 60 | 16 of 20 (58%–92%) | **Not met** (1 unconfirmed result delivered) |
| [ranking-v1](evals/fixtures/ranking-v1/README.md) | 6 cases whose result depends on the sort direction | 15 of 18 | 4 of 6 (30%–90%) | **Not met** |
| [boundary-v1](evals/fixtures/boundary-v1/README.md) | 4 cases on the line between "the tools cannot do this" and ordinary arithmetic | 11 of 12 | 3 of 4 (30%–95%) | **Not met** |

In total 174 of 189 runs and 52 of 63 cases passed, so **the bar is not met**. The 15 failed runs:

- **Unconfirmed result delivered, 1 run.** Asked how many important donors each region has, with "important" defined nowhere, the agent counted every donor instead of asking. It said so in the answer, and the other two runs did ask.
- **A model review asked about or rejected something the data does not contain, 5 runs,** such as ties or zero actuals.
- **Other stops although the task was possible, 7 runs.** Twice no tool could keep one row per text ID, twice the final review could not see row values, once it rejected a chart's percent setting, and twice the planner ran out of attempts.
- **Correct answer rejected by the grading rules, 2 runs.**

Those two rules were fixed on 2026-12-27, before looking at how scores would change. Time series are now graded by the order of their rows instead of requiring a `sort` step, and an extra table that only repeats rows of the main one no longer blocks grading. Regrading every recorded run changed 6 results, all from fail to pass. This run becomes 176 of 189 runs and 53 of 63 cases, and the first heldout-v2 run 52 of 60; no verdict changes. The tables on this page keep the original scores.

No run misread a date or ranked in the wrong direction. The 29 cases also run at `bac861e` went from 84 to 82 of 87, too close to tell whether anything changed.

Since that run, commits `575077e` and `2c40b1e` let the tools take the earliest or latest date and keep one row per text ID. In targeted reruns the two cases that lacked this, `payments_by_channel` and `latest_order_per_customer`, went from 1 of 3 to 3 of 3 runs each. The full set has not been rerun on these commits.

[terms-v1](evals/fixtures/terms-v1/README.md) was then written to measure how often the agent fails to ask about an undefined term. On 2026-12-27 (commit `1e25e3d`, 8 cases, 3 runs each) it asked in all 15 runs with an undefined term and never asked needlessly in the 9 runs where the term was defined. The first run scored 23 of 24 and missed the bar: one control question could be read two ways and one run took the other reading. After rewording that question it passed 3 of 3; the other cases were not rerun. The agent was not changed.

Commit `4c5c4a0` then lets the final review see the first 8 rows of every output table. In `budget_usage` it had turned down 2 of 3 correct results because it could not see which department has a zero budget; in 3 new runs it turned down none. Four related cases were rerun 3 times each and passed 9 of 12 runs (10 with the fixed grading rules), with no wrong result. The 3 failures have other causes: the old rule on a second table, a needless question about ties, and a rejected percent setting on a chart. The sample is small and the full set has not been rerun.

**This is not accuracy on unseen questions.** The agent has been changed in response to failures in these suites. The first heldout-v2 run above is the only recent result on unseen cases. The suites are also small, so the intervals are wide.

### Single runs during development

| Suite | Results (1 run each) |
| --- | --- |
| [synthetic-v2](evals/fixtures/synthetic-v2/README.md) (8 cases, now part of v3) | 4 runs: 7 → 5 → 6 → 8 of 8 |
| synthetic-v3 | 7 full runs: 11 → 14 → 15 → 14 → 15 → 15 → 16 of 16 |
| heldout-v1 | **First run, not tuned: 8 of 9.** After fixing the failure: 9 of 9 |

These come from tuning while developing, mostly on uncommitted work. Apart from heldout-v2, the first heldout-v1 run is the only untuned score. Its one failure was a real defect: when two columns could each be the member join key, the agent assumed one instead of asking. A check in code now catches this: plan validation stops and asks when another column matches the join key equally well and nothing the user wrote names the pair.

Method and case design: [evals/README.md](evals/README.md). Earlier run snapshots kept in the repo and how to read them: [eval-results/README.md](eval-results/README.md) (both in Chinese). The full records of the 3-run results above are not in the repo; you can rerun them at that commit, though model output varies between runs.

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

Limits: UTF-8 or Big5 CSV, XLSX and XLS files; 50 MB per file and 200,000 rows per table. It is a single-user, single-machine prototype with no accounts. Full data stays in the local `.data` folder. The model only receives column summaries and the specific results the tools compute, including, for each output table, the first 8 rows and, when it is longer, the rows holding each numeric column's highest and lowest value. These can be original rows when the output is not aggregated. With a cloud LLM, all of this is sent to the configured service, even for an analysis the final review rejects.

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
