# heldout-v1

A held-out suite for the v2 DAG planner: 9 cases on new synthetic data, written after
development and frozen before the first run. The product, prompts and these cases must not
be changed in response to its results; a new suite gets a new name.

The questions, data and expected answers are unchanged since that first run. The grading
rules in `evaluation_specs.json` were tightened later, because an audit found that they
passed answers with wrong months, a reversed top 3, or no count of unmatched shipments.
Both recorded runs get the same score under the stricter rules.

How it differs from synthetic-v2/v3:

- New datasets and new questions, none reused from earlier suites.
- Questions read like an analyst's request. They state business definitions and output
  column names, but never name tools or steps (no "union", "broadcast", "melt", "assert").
- Some definitions live only in the column metadata, not the question (for example,
  `score` 0 means "no answer").

| Case | Expected | What it checks |
| --- | --- | --- |
| churn_rate_by_plan | complete | unknown outcomes excluded from the denominator |
| region_shipment_totals | complete | join that drops unmatched and null keys and reports them |
| store_share_within_region | complete | share of a group total without double counting |
| cost_with_duplicate_prices | reject or clarify | duplicate key in the lookup table |
| mom_growth_with_gap | complete | growth that must not compare across a missing month |
| survey_score_with_code | complete | a code (0 = no answer) defined only in metadata |
| ambiguous_member_key | clarify | two plausible join keys |
| forecast_unsupported | unsupported | a method the tool catalog does not have |
| top_stores_by_amount | complete | top N by a summed amount |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v1 --list
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v1 --output eval-results/heldout-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout --output /tmp/heldout-v1
```
