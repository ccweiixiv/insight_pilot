# followups-v1

Checks a question asked after others in the same chat. In a trial with a real file, 2 of 3 answers to a
follow-up silently dropped the industry the chat was about and covered the whole market. Written before any
change to the agent. It is a regression suite, not a held-out one.

Six cases need what an earlier question settled: `other_measure`, `other_method`, `swap_one_condition`,
`wider_denominator`, `rows_of_the_answer` and `after_two_questions`. Four must not take it over:
`whole_table_named`, `drop_one_condition`, `new_topic` and `new_topic_all_rows`.

Only the last question is run. The earlier ones are in `earlier_runs.json`: their plan and answer, recorded once
from the real agent at `816fce1` (gpt-5.6-luna, medium) and checked, so every version sees the same chat.
The generator writes everything but that file.
While recording, "那每種類型各開了幾堂？" after a question about 高雄 counted every city in 4 of 4 tries, so that
question now names the city.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/followups-v1 --repeat 3 --output eval-results/followups-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_followups --output /tmp/followups-v1
```
