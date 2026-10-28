# synthetic-v2

這是一套完全合成、專門驗證 `workflow_version=2` 可組合 DAG 的資料，不含真實個資。

涵蓋：同 schema union、單列總計 broadcast、累計營收轉單季、跨年度季增率、full join
空鍵、固定分箱、寬表 melt、日期歧義澄清、唯一鍵 assert，以及純 table 輸出。

- `metadata.json`：上傳後應套用的資料集與欄位說明。
- `golden_cases.json`：可直接送入 App 的問題、預期結果與核對重點。
- `evaluation_specs.json`：必要工具集合與數值評分規格；不限制等價 DAG 的步驟順序。
- `manifest.json`：CSV 列數與 SHA-256，避免測試資料被無意修改。

```bash
# 只列出案例，不呼叫模型
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 --list

# 使用已設定的真實模型執行整套評測
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v2 \
  --output eval-results/synthetic-v2
```

要重新產生到新的目錄：

```bash
uv run python -m scripts.generate_eval_data_v2 --output /tmp/synthetic-v2-check
```
