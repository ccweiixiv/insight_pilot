# Insight Pilot 真實模型評測

- 模型：codex / gpt-5.6-luna
- Git：5087c4c858fa030f584a7196137199b88fafec97（dirty worktree）
- 案例：8/8 通過
- 總耗時：247.7 秒

| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | Trace | 結果 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| union_region_totals | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| broadcast_region_share | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| quarterly_ytd_to_qoq | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| full_join_null_keys | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| fixed_score_bins | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| reshape_defect_counts | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| ambiguous_mixed_dates | 1 | clarify | clarify | 100% | 100% | 100% | 通過 |
| duplicate_key_assertion | 1 | reject | reject | 100% | 100% | 100% | 通過 |
