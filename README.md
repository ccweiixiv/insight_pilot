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

### Unseen questions: heldout-v3 (3 runs per case)

2026-12-27, commit `ee3c5ee` (clean working tree), gpt-5.6-luna through the Codex SDK, effort medium. [heldout-v3](evals/fixtures/heldout-v3/README.md) has 16 new cases, committed before the last changes to the agent and before any run. This is their first run.

| Runs passed | Cases passing all 3 runs (95% interval) | Verdict |
| ---: | ---: | --- |
| 44 of 48 | 13 of 16 (57%–93%) | **Not met** |

No run delivered a wrong number. The 4 failed runs come from 3 cases:

- **Right answer that the grader could not read, 2 runs.** The answer named both branches that were left out, but on two lines, and the rule looked at one line at a time. With the rule fixed, the same recordings score 46 of 48 runs and 14 of 16 cases (64%–97%), which is still below the bar.
- **A right objection was dismissed, 1 run.** The plan would leave a class without any passing student empty instead of 0. The plan review said so, but the state it named for the lookup was not quite the one it meant, so the plan went through. The final review caught it after the user had approved, and nothing was delivered.
- **The plan review contradicted itself, 1 run.** It rejected a moving average for needing 3 months, then rejected the next plan for not needing them.

All 6 runs that asked for an unsupported method were refused, and all 6 that had to ask or stop did so. The agent has not been changed in response to this run.

### First run of the previous unseen suite: heldout-v2 (3 runs per case)

2026-12-24, commit `b30cf3a` (clean working tree), gpt-5.6-luna through the Codex SDK, effort medium. [heldout-v2](evals/fixtures/heldout-v2/README.md) has 20 new cases that were committed before any model saw them. This is their first run.

| Runs passed | Cases passing all 3 runs (95% interval) | Verdict |
| ---: | ---: | --- |
| 51 of 60 | 16 of 20 (58%–92%) | **Not met** |

The 9 failed runs come from 4 cases:

- **Wrong result delivered, 3 runs.** Asked for the top 2 players in each district, the agent returned the bottom 2 in all three runs. The `window` tool always sorts ascending and ignores an earlier descending sort, its description does not say so, and both model reviews approved the plan. The written answer did point out that the ranking looked inconsistent.
- **Stopped although the task was possible, 5 runs.** Twice the planner found no accepted way to state how many rows were excluded. Three times the final review turned down a correct calculation: twice because it is not shown row-level values, once over the month format.
- **Correct answer that the grader could not read, 1 run.** The agent added a second table with the same columns. The rule was fixed before the run, so it counts as a failure; the case failed its other two runs anyway.

All 9 runs that asked for an unsupported method were refused correctly, all 9 that had to ask or stop did so, and no run asked a needless question. Regraded on 2026-12-29 with the check on highest and lowest rows, 2 more runs fail: `payments_by_channel` had the right table but named the wrong top channel. The cases lean towards known weak spots, so this is not an estimate for everyday questions either. From now on heldout-v2 is a regression suite.

**Fixed since then:** commit `dc556ce` lets `window` state its sort direction. On [ranking-v1](evals/fixtures/ranking-v1/README.md), 6 new cases written before the fix, wrong rankings went from 5 of 18 runs to none, and runs passed from 11 to 15. The suite still misses its bar (4 of 6 cases pass all 3 runs), because the plan review asked about ties that do not occur in the data.

Commit `18104c4` stops an upload from guessing the day and month order. Text becomes a date only when one reading fits every value; otherwise the original text is kept. On [dates-v1](evals/fixtures/dates-v1/README.md), 8 new cases written before the fix, runs that misread the dates or guessed an unknown order went from 14 of 24 to none, and runs passed from 1 to 13. The suite still missed its bar at that commit (3 of 8 cases pass all 3 runs), mostly because no tool could write a date as `YYYY-MM` text, so the final review rejected correct totals. Commit `be34ed4` lets `cast` do that, and dates-v1 now meets its bar: 24 of 24 runs, 8 of 8 cases. These numbers come from the same 8 cases used to develop the fixes. Files uploaded before `18104c4` keep their old dates and must be uploaded again.

### Regression suites (3 runs per case)

2026-12-30, commit `c173d7a` (clean working tree), gpt-5.6-luna through the Codex SDK, effort medium. A suite meets the bar when no run delivers a wrong or unconfirmed result and at least 90% of its regression cases pass all three runs (details in [evals/failure_modes.md](evals/failure_modes.md), in Chinese).

| Suite | Contents | Runs passed | Cases passing all 3 runs (95% interval) | Verdict |
| --- | --- | ---: | ---: | --- |
| [dates-v1](evals/fixtures/dates-v1/README.md) | 8 cases on dates written as text in an upload | 24 of 24 | 8 of 8 (68%–100%) | Met |
| [heldout-v1](evals/fixtures/heldout-v1/README.md) | 9 cases. Questions state business definitions but never name tools. | 27 of 27 | 9 of 9 (70%–100%) | Met |
| [synthetic-v3](evals/fixtures/synthetic-v3/README.md) | 8 edge cases (union, broadcast, YTD to quarter-over-quarter, full join with null keys, binning, reshape, ambiguous dates, duplicate keys) plus 8 slices of public real-world data (UCI, SEC, Taiwanese financial indicators, etc.) | 48 of 48 | 16 of 16 (81%–100%) | Met |
| [heldout-v2](evals/fixtures/heldout-v2/README.md) | 20 cases, no longer unseen | 60 of 60 | 20 of 20 (84%–100%) | Met |
| [heldout-v3](evals/fixtures/heldout-v3/README.md) | 16 cases, no longer unseen | 47 of 48 | 15 of 16 (72%–99%) | Met |
| [ranking-v1](evals/fixtures/ranking-v1/README.md) | 6 cases whose result depends on the sort direction | 17 of 18 | 5 of 6 (44%–97%) | **Not met** |
| [boundary-v1](evals/fixtures/boundary-v1/README.md) | 4 cases on the line between "the tools cannot do this" and ordinary arithmetic | 12 of 12 | 4 of 4 (51%–100%) | Met |
| [terms-v1](evals/fixtures/terms-v1/README.md) | 8 cases on business terms with and without a definition | 24 of 24 | 8 of 8 (68%–100%) | Met |
| [answers-v1](evals/fixtures/answers-v1/README.md) | 4 cases whose highest and lowest rows come after the 8 rows the answer step sees | 11 of 12 | 3 of 4 (30%–95%) | **Not met** |
| [asides-v1](evals/fixtures/asides-v1/README.md) | 4 cases that fix the columns of the table and also want one number in the text | 12 of 12 | 4 of 4 (51%–100%) | Met |
| [units-v1](evals/fixtures/units-v1/README.md) | 10 cases on converting a value to another unit, with 3 controls that need no conversion | 30 of 30 | 10 of 10 (72%–100%) | Met |
| [followups-v1](evals/fixtures/followups-v1/README.md) | 10 questions asked after others in the same chat, 4 of them controls that must not take old conditions over | 30 of 30 | 10 of 10 (72%–100%) | Met |

In total 342 of 345 runs and 112 of 115 cases passed, 2 of the 12 suites miss **the bar**, and no wrong result was delivered. As graded at the time it was 341 and 111: one answer to `revenue_as_stored` (units-v1) rightly said 再其次 ("next after that") of the third row, and the grader read it as the second. The grader is fixed; of all stored answers only this one is judged differently.

All 3 failures are questions the agent can answer, stopped by the final review after the user had confirmed:

- `visitors_by_month` (answers-v1): the numbers were right, but the table put `total_visitors` before `month`, not in the order the user listed them.
- `three_month_average` (heldout-v3): the plan review first sent back a sound plan, and the new one averaged months without enough history. The final review was right to stop it.
- `running_deposits` (ranking-v1): the plan did not write the month as YYYY-MM as asked, and the plan review missed it.

**Fixed since then** (`5b539e0`): before the plan is shown, the program puts named columns in the order the user listed them and writes a date that only knows its month or quarter that way, not as midnight on the first. The two plans that failed over this pass the final review 3 times out of 3 each once arranged, and of 1,730 stored plans 34 change and all stay right. The full suites have not been rerun since.

**What changed since `ee64a62`:** the full run before this one (2026-12-28, `ee64a62`, without followups-v1) passed 308 of 315 runs and 99 of 105 cases. On the same 11 suites `c173d7a` passes 312 and 102. The difference in cases is within the error margin, so it does not show an overall gain, but each change was measured by itself:

- **Highest and lowest rows** go to the answer step for every table of 2 or more rows. At `ee64a62`, 3 runs had the right table but text that named the wrong row (`payments_by_channel` twice, `spend_by_age_group` once). None did this time.
- **Follow-up questions:** in a trial with a public file, answers to a follow-up twice dropped the industry the chat was about. Since `699beb6` the plan is made with the earlier questions and their confirmed conditions inside the request. The followups-v1 runs that need the chat went from 7 of 18 to 16 of 18, and to 18 of 18 at `c173d7a`. The design was chosen on these same cases. `other_method` dropped the condition in 2 of 3 runs at `699beb6` and nothing was changed for it since, so it can still happen.
- **Looking up missing rows the right way round** (`c173d7a`): when the plan review worried that there may be no such row, two ways of writing it were looked up backwards and kept sound plans blocked. On 426 stored reviews 36 more plans go through, all with the right result when run, and none is newly blocked.

The other 4 failures at `ee64a62` were runs that stopped without an answer (`revenue_growth_by_month`, `churn_rate_by_plan`, `students_passing_all`, `closing_stock`). All four cases passed this time, but nothing was changed for them.

**What changed since `ee3c5ee`:** the planner names the two units of a conversion and the program works out the factor. In a trial with a public file, 仟元 (thousands) to 億元 (hundred millions) once came out ten times too large and both model reviews missed it. units-v1 was written for this: 29 of 30 runs before the change, with one value ten times too large, and 30 of 30 after. The older suites have no plan that uses the new conversion, so they only check that nothing else got worse. On those 10 suites `ee3c5ee` passed 281 of 285 runs and 91 of 95 cases under the current grading rules, and `ee64a62` passed 278 and 89, too close to tell apart.

The two earlier full runs below are reported as graded at the time. With the check on highest and lowest rows, `ee3c5ee` scores 235 of 237 runs and 77 of 79 cases, and `7e5cd16` 219 of 225 and 70 of 75. The extra failures are all `payments_by_channel` naming the wrong top channel, so heldout-v2 did not really meet its bar in either run. `64e8004`, mentioned further down, goes from 235 to 234 of 237.

The full run at `ee3c5ee` (2026-12-27) passed 236 of 237 runs and 78 of 79 cases, not counting heldout-v3, and every suite in it was judged to meet the bar. The failed run is `duplicate_key_assertion`: the user asks to stop if an ID repeats, and it does. The plan was right, but the plan review rejected it three times because the check would fail. The agent stopped, but not for the reason the user asked for.

The full run at `7e5cd16`, earlier on 2026-12-27, passed 221 of 225 runs and 71 of 75 cases (asides-v1 did not exist yet). All 4 failures were the plan review blocking sound plans. Changes between it and `ee3c5ee`:

- **The plan review's worries about the data are looked up.** It sees column summaries only, so it used to block plans over a zero denominator or a missing month that the data does not have. It now names the state, and code looks for it in the source tables. If none of the states occurs, the plan goes through.
- **A number wanted in the text gets its own small table.** Before, the plan was rejected whether it computed the number separately, added it as a column, or left it out. asides-v1 was written for this: 10 of 12 runs before the change, 12 of 12 after.
- The plan review is told that the highest and lowest rows are supplied, and a few facts about joins, renamed columns and empty text.
- An output column the user named is no longer taken for one the data should already have. This had failed `top_two_per_district` in 2 of 3 runs at `64e8004`, whose full run passed 235 of 237.
- An objection that has nothing to do with the data gets its own field and always blocks. Before, it was dismissed together with a data worry.
- A model reply that is not valid JSON is asked for again once. No reply in the full run was invalid, so only the unit tests cover this.

[review-v1](evals/review-v1/README.md) tests the plan review alone on 42 chosen plans, 3 runs each. The bar was set before each run:

| Commit | Sound plans blocked (of 78) | Broken plans let through (of 48) | Bar: at most 12 and 3 |
| --- | ---: | ---: | --- |
| `c8e22b3`, before the lookup | 32 | 3 | Not met |
| `525421c` | 19 | 0 | Not met |
| `381a5e2` | 4 | 3 | Met |
| `be0a3db` | 0 | 3 | Met |
| `0f9fde8` | 1 | 4 | Not met |
| `8ac48da` | 4 | 4 | Not met |
| `64e8004` | 1 | 0 | Met |
| `ee3c5ee` | 6 | 0 | Met |
| `ee64a62` | 5 | 0 | Met |
| `c173d7a` | 4 | 1 | Met |

The later versions were written after reading the mistakes of the ones before them, so their scores say little about plans it has not seen.

**Known weakness:** the lookup searches the source tables for the state the review names. If the review names the wrong state, or one that exists only after a calculation, a right objection can be dismissed. In the full run at `ee3c5ee` all 39 dismissals ended in a correct result, and in the first heldout-v3 run 1 of 11 did not. At `ee64a62` 43 of 45 did; the final review stopped the other two, one of them rightly. At `c173d7a` 46 runs had such a dismissal and 45 ended right; the other is the column order above.

The run before those (2026-12-26, commit `2f542ea`) passed 174 of 189 runs and 52 of 63 cases, or 176 and 53 with the grading rules as fixed on 2026-12-27, and delivered one unconfirmed result. Main changes between it and `7e5cd16`:

- Tools can take the earliest or latest date and keep one row per text ID.
- The final review sees the first 8 rows of every output table. It had rejected correct results because it could not see which department has a zero budget.
- For outputs with 2 or more rows, the written answer gets the rows with each numeric column's highest and lowest value, computed from the full table. Before, an answer about 13 months named the wrong lowest month, which no suite caught; answers-v1 was written for this. It used to apply only to tables longer than 8 rows, but answers about 3 rows went wrong too: replaying only the answer step, 20 times each for two cases, wrong rankings fell from 8 of 40 to 0.
- Before the plan is shown, code sets the percent axis of growth charts and removes helper date columns from tables whose columns the user named. The final review used to reject these after the user had approved.
- Two grading rules no longer reject correct answers: time series are graded by row order instead of a required `sort` step, and an extra table that repeats rows of the main one is accepted.

The first terms-v1 run (commit `1e25e3d`) scored 23 of 24; one question that could be read two ways was reworded afterwards.

**This is not accuracy on unseen questions.** The agent has been changed in response to failures in these suites. The first runs of heldout-v3 and heldout-v2 above are the only recent results on unseen cases. The suites are also small, so the intervals are wide.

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
3. **Plan:** ask a question. Cross-table plans show the join keys, join type and cardinality (one-to-one, many-to-one). If a required relationship is unclear, the agent asks before re-planning. No analysis step runs and nothing is charted before you confirm; if the plan review worries about a state of the data, such as a zero denominator, the program only looks up whether the source has it.
4. **Result:** after confirmation the DAG runs, the result is reviewed, and you get charts plus CSV and HTML exports.

Multi-table analysis needs `DEMO_MODE=false` and a working model. Sources are kept separate and referenced as `data_<dataset_id>::<column>`; rows are never assumed to be aligned by position.

Limits: UTF-8 or Big5 CSV, XLSX and XLS files; 50 MB per file and 200,000 rows per table. It is a single-user, single-machine prototype with no accounts. Full data stays in the local `.data` folder. The model only receives column summaries and the specific results the tools compute, including, for each output table, the first 8 rows and the rows holding each numeric column's highest and lowest value. These can be original rows when the output is not aggregated. With a cloud LLM, all of this is sent to the configured service, even for an analysis the final review rejects.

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
