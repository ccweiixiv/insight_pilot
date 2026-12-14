# Insight Pilot 真實模型評測

- 模型：codex / gpt-5.6-luna
- Git：869f42be06af123d18f878d20abd3f339ed83a9f
- 案例：8/9 通過
- 總耗時：862.3 秒

| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | Trace | 結果 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| churn_rate_by_plan | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| region_shipment_totals | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| store_share_within_region | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| cost_with_duplicate_prices | 1 | reject | clarify | 100% | 100% | 100% | 通過 |
| mom_growth_with_gap | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| survey_score_with_code | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| ambiguous_member_key | 1 | clarify | complete | 100% | 100% | 100% | 失敗 |
| forecast_unsupported | 1 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| top_stores_by_amount | 1 | complete | complete | 100% | 100% | 100% | 通過 |

## 失敗摘要

### ambiguous_member_key / 第 1 輪

- 結果類型預期 ['clarify'] 之一，實際 complete
