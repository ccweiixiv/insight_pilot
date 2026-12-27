# asides-v1

Checks questions that fix the columns of the table and also want one number in the text, such
as how many rows were left out. In the full run at `be0a3db`, 3 of 4 failures were such
questions: the plan either computed the number in a step nothing used, added it to the table
as an extra column, or left it out, and each was rejected in turn. Written before any change to
the agent. It is a regression suite, not a held-out one.

| Case | What the answer must state |
| --- | --- |
| fines_collected | the sum of the amounts left out |
| delivery_days_by_zone | the count of rows left out, over two statuses |
| members_per_event | the count of duplicates removed |
| hours_by_team | the hours of staff missing from the second table |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/asides-v1 --repeat 3 --output eval-results/asides-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_asides --output /tmp/asides-v1
```
