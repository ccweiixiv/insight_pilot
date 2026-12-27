# heldout-v3

16 unseen cases for the v2 DAG planner, on new synthetic data. It replaces heldout-v2 as the
held-out suite, which has guided fixes since its first run. The suite is frozen before its
first run, and only that first run is a held-out result: the product, prompts and cases must
not be changed in response to it, and any later run is a regression run.

| Case | Expected | What it checks |
| --- | --- | --- |
| new_customers_by_month | complete, ordered | the first order of each customer; a month without any is left out |
| late_deliveries | complete, must state | comparing two dates; orders without a delivery date |
| closing_stock | complete | adding and subtracting by kind; an item without moves stays |
| clerks_above_store_average | complete | an average of totals, compared within the store |
| revenue_change_by_branch | complete, must state | two years side by side; branches with only one year |
| median_room_price | complete | the column description says that 0 is not a price |
| spend_by_age_group | complete, ordered | the user's own age groups, both ends included |
| water_used_per_meter | complete | the last value by date, which is not the highest |
| students_passing_all | complete | a condition over all rows of a student; a class with 0 |
| products_never_sold | complete | rows without a match in a second table |
| three_month_average | complete, ordered | a moving average that stays empty until it has 3 months |
| price_per_ping | complete | a ratio of sums, not the mean of ratios |
| ad_cost_effect | unsupported | regression |
| similar_shoppers | unsupported | clustering, without naming the method |
| bargain_deals | clarify | "a good deal" is defined nowhere |
| total_if_no_missing_day | reject or clarify | the user's own stop condition is met |

The expected answers are written by hand in the generator and recomputed with pandas in
`tests/test_heldout_v3_eval.py`. The same tests check that a typical mistake in each case
fails, and that every case can be completed with the current tools by running a hand-written
plan. No model of the kind under test has seen the cases before the first run.

The first run (2026-12-27, `ee3c5ee`, 3 runs per case) passed 44 of 48 runs and 13 of 16 cases,
with no wrong result delivered. Reading the failures showed one grading mistake: both branch
names had to be on one line with the word for "left out", and two right answers gave them on
two lines, one of them as "missing 2024 revenue" under a heading. With that rule fixed the same
recordings score 46 of 48 and 14 of 16. Nothing else in the suite has been changed.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/heldout-v3 --repeat 3 --output eval-results/heldout-v3
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_heldout_v3 --output /tmp/heldout-v3
```
