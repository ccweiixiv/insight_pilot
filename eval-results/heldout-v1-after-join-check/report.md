# Insight Pilot 真實模型評測

- 模型：codex / gpt-5.6-luna
- Git：cac2f71115ea3e8b090af5001f9dadb47880ceca
- 案例：9/9 通過
- 總耗時：627.0 秒

| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | Trace | 結果 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| churn_rate_by_plan | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| region_shipment_totals | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| store_share_within_region | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| cost_with_duplicate_prices | 1 | reject | clarify | 100% | 100% | 100% | 通過 |
| mom_growth_with_gap | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| survey_score_with_code | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| ambiguous_member_key | 1 | clarify | clarify | 100% | 100% | 100% | 通過 |
| forecast_unsupported | 1 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| top_stores_by_amount | 1 | complete | complete | 100% | 100% | 100% | 通過 |
