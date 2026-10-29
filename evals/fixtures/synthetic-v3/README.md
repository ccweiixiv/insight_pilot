# synthetic-v3

這是一套混合資料評測包：沿用 synthetic-v2 的 8 個精確邊界案例，另加入 8 個由公開真實資料
建立的固定小型切片，共 16 個 `workflow_version=2` DAG 案例。切片不含姓名、地址或直接個資。

真實來源涵蓋 UCI Online Retail II、UCI Bike Sharing、UCI Bank Marketing、台灣政府每月金融指標、
聯徵中心企業營收，以及 SEC Apple Company Facts。各資料的來源、授權、選取規則、下載日期與原始
檔 SHA-256 記錄於 `metadata.json` 與 `manifest.json`。

Kaggle competition 資料通常需要登入並同意競賽條款，因此不直接提交。未來可在確認授權後，另以
Store Sales 或 M5 的固定切片擴充大型多表壓力測試。

```bash
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3 --list
uv run python -m scripts.run_evals --suite evals/fixtures/synthetic-v3   --output eval-results/synthetic-v3
```

重新產生至新目錄：

```bash
uv run python -m scripts.generate_eval_data_v3 --output /tmp/synthetic-v3-check
```
