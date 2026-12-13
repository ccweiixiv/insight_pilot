# Insight Pilot 真實模型評測

- 模型：codex / gpt-5.6-luna
- Git：b60d87d1897ea8b1f6cbc426e2a1a89897a3b921
- 案例：10/10 通過
- 總耗時：373.1 秒

| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | Trace | 結果 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| event_rates | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| conditional_distribution | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| correlation | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| filtered_mean | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| join_totals | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| ambiguous_join | 1 | clarify | clarify | 100% | 100% | 100% | 通過 |
| duplicate_join | 1 | reject | clarify | 100% | 100% | 100% | 通過 |
| observed_growth | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| unsupported_method | 1 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| presentation_revision | 1 | complete | complete | 100% | 100% | 100% | 通過 |
