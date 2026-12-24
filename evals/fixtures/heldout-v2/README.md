# heldout-v2

20 unseen cases for the v2 DAG planner, on new synthetic data. It replaces heldout-v1 as the
held-out suite, because several fixes were guided by heldout-v1. The suite is frozen before
its first run, and only that first run is a held-out result: the product, prompts and cases
must not be changed in response to it, and any later run is a regression run.

It leans towards what the earlier suites hardly covered:

- **Asking would be wrong** (3 cases): the question looks open, but the dataset or column
  description settles it.
- **The answer must state what was left out** (4 cases): the user asks for the number of
  excluded rows, or for the group that has no result.
- **The order of the rows matters** (5 cases).
- **Methods the system does not have** (3 cases), next to 2 look-alikes that only need
  ordinary arithmetic.

| Case | Expected | What it checks |
| --- | --- | --- |
| loans_by_month | complete, ordered | day/month order given only in the column description |
| repair_cost_by_site | complete | two columns match the key; the column description names the right one |
| active_members_by_branch | complete | "active" is defined in the dataset description; one branch has none |
| budget_usage | complete, must state | zero denominator with a stated policy |
| clinic_wait_time | complete, must state | excluded rows hold a 0 that would lower the average |
| payments_by_channel | complete, must state | records sent twice count once |
| pm25_by_station | complete, must state | a station without any reading stays in the table |
| best_rated_restaurants | complete, ordered | minimum number of ratings, not of reviews |
| courses_by_signups | complete, ordered | descending count, ties by ascending code |
| shirts_by_size | complete, ordered | S, M, L, XL is neither alphabetical nor by quantity |
| top_two_per_district | complete, ordered | top N within each group |
| complaints_per_vendor | complete | vendors without complaints count as 0 |
| landing_page_rates | complete | comparing two rates is not a statistical test |
| annual_power_estimate | complete | an estimate by the user's own formula is not a forecast |
| landing_page_significance | unsupported | statistical test, on the same data as the rates |
| likely_to_leave | unsupported | predicted probability, without naming a method |
| feedback_sentiment | unsupported | classifying text by meaning |
| important_donors | clarify | "important" is defined nowhere |
| travel_cost_in_twd | clarify | three currencies and no exchange rates |
| stock_total_if_valid | reject or clarify | the user's own stop condition is met |

The expected answers are written by hand in the generator and recomputed with pandas in
`tests/test_heldout_v2_eval.py`. The same tests check that a typical mistake in each case
fails, and that every case can be completed with the current tools by running a
hand-written plan. No model has seen the cases before the first run.

Specs do not list required tools: any plan that delivers the right table passes.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v2 --list
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v2 --repeat 3 --output eval-results/heldout-v2
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout_v2 --output /tmp/heldout-v2
```
