# answers-v1

Checks that the written answer is right about a table longer than 8 rows. The step that writes
the answer is shown the first 8 rows of each output; on 2026-12-27 an answer about 13 months
named the wrong lowest month because the real one was in row 12. Written before any change to
the agent. It is a regression suite, not a held-out one.

| Case | Rows | What the answer must state |
| --- | ---: | --- |
| visitors_by_month | 18 | the highest (row 16) and lowest (row 14) month of a total |
| revenue_growth_by_month | 14 | the highest (row 12) and lowest (row 11) month of a growth rate |
| score_by_course | 12 | the highest (row 11) and lowest (row 10) course of an average |
| tied_shelves | 11 | both shelves that share the highest total (rows 9 and 11) |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/answers-v1 --repeat 3 --output eval-results/answers-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_answers --output /tmp/answers-v1
```
