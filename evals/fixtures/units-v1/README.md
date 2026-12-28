# units-v1

Checks whether a value stated in one unit comes out right in another. Written after the TWSE
trial, where 5,472,054 仟元 was once delivered as 547.21 億元 instead of 54.72, and before the
agent was changed.

| Case | Conversion |
| --- | --- |
| company_revenue_yi | 仟元 to 億元, unit stated for the file only |
| region_sales_yi | 仟元 to 億元 |
| average_order_wan | 元 to 萬元 |
| budget_yi | 萬元 to 億元 |
| port_weight_tonnes | 公斤 to 公噸 |
| machine_hours | 分鐘 to 小時 |
| domestic_revenue_yi | 仟元 and 萬元 to 億元, then subtracted |
| revenue_as_stored | none (control) |
| cases_per_100k | none, 100,000 is the base of a rate (control) |
| sales_share | none, a percentage (control) |

The first run (2026-12-28, `15b7d03`, before the change, 3 runs per case) passed 29 of 30 runs:
`company_revenue_yi` was once ten times too large. With the factor worked out by the program
(`ee64a62`) all 30 passed.

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/units-v1 --repeat 3 --output eval-results/units-v1
```

To regenerate into a new directory:

```bash
uv run python -m scripts.generate_eval_data_units --output /tmp/units-v1
```
