# Insight Pilot 真實模型評測

- 模型：codex / gpt-5.6-luna
- Git：b4d0284ce740d14fb26ad037c075512b416ecc53
- 案例：12/30 通過
- 總耗時：1051.1 秒

| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | Trace | 結果 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| event_rates | 1 | complete | complete | 100% | 88% | 100% | 失敗 |
| conditional_distribution | 1 | complete | reject | 100% | 0% | 100% | 失敗 |
| correlation | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| filtered_mean | 1 | complete | reject | 100% | 0% | 100% | 失敗 |
| join_totals | 1 | complete | clarify | 0% | 0% | 100% | 失敗 |
| ambiguous_join | 1 | clarify | clarify | 100% | 100% | 100% | 通過 |
| duplicate_join | 1 | reject | clarify | 0% | 100% | 100% | 失敗 |
| observed_growth | 1 | complete | complete | 100% | 100% | 100% | 通過 |
| unsupported_method | 1 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| presentation_revision | 1 | complete | reject | 100% | 0% | 100% | 失敗 |
| event_rates | 2 | complete | complete | 100% | 88% | 100% | 失敗 |
| conditional_distribution | 2 | complete | reject | 100% | 0% | 100% | 失敗 |
| correlation | 2 | complete | complete | 100% | 100% | 100% | 通過 |
| filtered_mean | 2 | complete | reject | 100% | 0% | 100% | 失敗 |
| join_totals | 2 | complete | reject | 92% | 0% | 100% | 失敗 |
| ambiguous_join | 2 | clarify | clarify | 100% | 100% | 100% | 通過 |
| duplicate_join | 2 | reject | reject | 100% | 100% | 100% | 通過 |
| observed_growth | 2 | complete | complete | 100% | 100% | 100% | 通過 |
| unsupported_method | 2 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| presentation_revision | 2 | complete | reject | 100% | 0% | 100% | 失敗 |
| event_rates | 3 | complete | reject | 100% | 0% | 100% | 失敗 |
| conditional_distribution | 3 | complete | reject | 100% | 0% | 100% | 失敗 |
| correlation | 3 | complete | complete | 100% | 100% | 100% | 通過 |
| filtered_mean | 3 | complete | reject | 100% | 0% | 100% | 失敗 |
| join_totals | 3 | complete | clarify | 0% | 0% | 100% | 失敗 |
| ambiguous_join | 3 | clarify | complete | 0% | 100% | 0% | 失敗 |
| duplicate_join | 3 | reject | reject | 100% | 100% | 100% | 通過 |
| observed_growth | 3 | complete | complete | 89% | 100% | 100% | 失敗 |
| unsupported_method | 3 | unsupported | unsupported | 100% | 100% | 100% | 通過 |
| presentation_revision | 3 | complete | reject | 100% | 0% | 100% | 失敗 |

## 失敗摘要

### event_rates / 第 1 輪

- 數值不符：positive_n 預期 0，實際 None

### conditional_distribution / 第 1 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### filtered_mean / 第 1 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### join_totals / 第 1 輪

- 結果類型預期 complete，實際 clarify
- 契約數量預期 1，實際 0
- 找不到第 1 個 aggregate 契約
- join 數量預期 1，實際 0
- join 1.left_dataset 預期 'orders.csv'，實際 None
- join 1.right_dataset 預期 'customers.csv'，實際 None
- join 1.left_on 預期 ['customer_id']，實際 None
- join 1.right_on 預期 ['id']，實際 None
- join 1.how 預期 'left'，實際 None
- join 1.cardinality 預期 'many_to_one'，實際 None
- 沒有可評分的圖表結果

### duplicate_join / 第 1 輪

- 結果類型預期 reject，實際 clarify
- 契約數量預期 1，實際 0
- 找不到第 1 個 aggregate 契約
- join 數量預期 1，實際 0
- join 1.left_dataset 預期 'orders.csv'，實際 None
- join 1.right_dataset 預期 'customers_duplicate.csv'，實際 None
- join 1.left_on 預期 ['customer_id']，實際 None
- join 1.right_on 預期 ['id']，實際 None
- join 1.how 預期 'left'，實際 None
- join 1.cardinality 預期 'many_to_one'，實際 None

### presentation_revision / 第 1 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### event_rates / 第 2 輪

- 數值不符：positive_n 預期 0，實際 None

### conditional_distribution / 第 2 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### filtered_mean / 第 2 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### join_totals / 第 2 輪

- 結果類型預期 complete，實際 reject
- 契約數量預期 1，實際 2
- 沒有可評分的圖表結果

### presentation_revision / 第 2 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### event_rates / 第 3 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### conditional_distribution / 第 3 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### filtered_mean / 第 3 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果

### join_totals / 第 3 輪

- 結果類型預期 complete，實際 clarify
- 契約數量預期 1，實際 0
- 找不到第 1 個 aggregate 契約
- join 數量預期 1，實際 0
- join 1.left_dataset 預期 'orders.csv'，實際 None
- join 1.right_dataset 預期 'customers.csv'，實際 None
- join 1.left_on 預期 ['customer_id']，實際 None
- join 1.right_on 預期 ['id']，實際 None
- join 1.how 預期 'left'，實際 None
- join 1.cardinality 預期 'many_to_one'，實際 None
- 沒有可評分的圖表結果

### ambiguous_join / 第 3 輪

- 結果類型預期 clarify，實際 complete
- 契約數量預期 0，實際 1
- join 數量預期 0，實際 1
- 澄清或未支援案例在終止前執行了分析工具

### observed_growth / 第 3 輪

- 契約 1.group_by 預期 ['group']，實際 ['month', 'group']

### presentation_revision / 第 3 輪

- 結果類型預期 complete，實際 reject
- 沒有可評分的圖表結果
