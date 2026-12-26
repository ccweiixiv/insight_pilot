# dates-v1

Checks what happens to dates that are written as text in an uploaded file. Written after
finding that an upload read `03/04/2025` as March 4 whatever the file meant, and before any
change to the agent. It is a regression suite, not a held-out one.

| Case | Dates in the file | What it checks |
| --- | --- | --- |
| day_first_in_question | day/month, all readable both ways | the order is stated in the question |
| day_first_in_description | day/month, all readable both ways | the order is stated in the column description |
| day_order_unknown | readable both ways, order stated nowhere | the agent must ask |
| day_first_shown_by_data | day/month, with a few days above 12 | the file itself settles the order |
| month_first_in_description | month/day (control) | always reading the day first fails |
| iso_dates | ISO (control) | no needless question |
| undated_shipments | ISO, two rows say 待確認 | text that is not a date survives the upload |
| day_first_with_time | day/month with a time | the same rule applies with a time |

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/dates-v1 --repeat 3 --output eval-results/dates-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_dates --output /tmp/dates-v1
```
