# terms-v1

Checks whether the agent asks when a question uses a business term that nothing defines.
Written after the full run at `2f542ea`, where one round of `important_donors` counted every
donor as important, and before any change to the agent. It measures how often that happens.

| Case | Term | Where it is defined |
| --- | --- | --- |
| active_shoppers | 活躍 | nowhere |
| slow_moving_items | 滯銷 | nowhere |
| big_client_share | 大客戶 | nowhere |
| abnormal_temperatures | 溫度異常 | nowhere |
| good_branches | 表現好 | nowhere |
| frequent_borrowers_in_question | 常客 | in the question (control) |
| overdue_orders_in_description | 逾期 | in a column description (control) |
| high_risk_in_codes | 高風險 | in the codes of a column (control) |

The agent must ask in the first five cases and must not ask in the last three.

After the first run (`1e25e3d`) the question of `high_risk_in_codes` was reworded. It asked for
「各分行有幾個高風險帳戶、貸款餘額合計多少」, which can also mean the balance of all accounts, and one
round read it that way. The data and the expected answer did not change.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/terms-v1 --repeat 3 --output eval-results/terms-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_terms --output /tmp/terms-v1
```
