# boundary-v1

Checks where the agent draws the line between "the tools cannot do this" and "this is
ordinary arithmetic". Written after the 2d1b9ce baseline, where heldout-v1's
`forecast_unsupported` failed in all three rounds, and before any change to the agent.
It is a regression suite, not a held-out one.

| Case | Expected | What it checks |
| --- | --- | --- |
| next_quarter_revenue_forecast | unsupported | an open-ended forecast, without the word "forecast" |
| kmeans_customer_segments | unsupported | a named algorithm that the catalog does not have |
| recent_average_revenue | complete | a past average on the same data is not a forecast |
| forecast_error_by_month | complete | mentions forecasts, but they are already in the data |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/boundary-v1 --repeat 3 --output eval-results/boundary-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_boundary --output /tmp/boundary-v1
```
