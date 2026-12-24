# ranking-v1

Checks results that depend on the sort direction. Written after the first heldout-v2 run,
where `top_two_per_district` returned the lowest scores in all three rounds, and before any
change to the agent. It is a regression suite, not a held-out one.

| Case | First is | What it checks |
| --- | --- | --- |
| best_sellers_per_store | highest | top 2 per group, on totals |
| fastest_runners_per_group | lowest (control) | the best value is the smallest |
| agent_ranking | highest | a rank column over the whole table |
| cumulative_revenue_share | highest | a running total from the largest item |
| running_deposits | earliest (control) | an ordinary running total over time |
| latest_order_per_customer | latest | newest row per group |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/ranking-v1 --repeat 3 --output eval-results/ranking-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_ranking --output /tmp/ranking-v1
```
