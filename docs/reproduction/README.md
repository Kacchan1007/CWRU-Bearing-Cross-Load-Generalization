# Reproduction scope · 可重現範圍

## Build local data

Use a Bash shell from the repository root and an isolated working directory. After downloading and verifying the 40 recordings, arrange them in the relative paths specified by the [official manifest](../../data/official_sources.csv) under the directory assigned to DATA_ROOT. Activate a suitable Python environment with NumPy and SciPy. The [environment notes](../../environment/README.md) record the historical versions.

```bash
DATA_ROOT="../cwru_work"
test -d "$DATA_ROOT/48k Drive End Bearking Fault Data" &&
test -d "$DATA_ROOT/Normal Baseline Data" &&
mkdir "$DATA_ROOT/processed" &&
python src/canonical/build_cwru_all_loads.py \
  --fault-dir "$DATA_ROOT/48k Drive End Bearking Fault Data" \
  --normal-dir "$DATA_ROOT/Normal Baseline Data" \
  --output-dir "$DATA_ROOT/processed"
```

The historical directory spelling is intentional. The chained checks stop if either input is missing or the output directory already exists. This round verified the flags and source statically. It did not rebuild arrays. The builder writes four NPZ files and manifests. Selected training and evaluation source is included for inspection. The historical lock, receipts, splits, checkpoints, and predictions remain in formal storage. See the canonical and Phase5 source guides for their respective constraints.

## Archived verification

- Delivery integrity and canonical Level 1/2 passed. Portability blockers remain.
- Level 3 Lite checked two frozen models on 14 fixed windows each. All 28 class decisions matched and all 280 probability elements were within the specified tolerance. The separate GPU placement requirement was unverified.
- Full end-to-end reproduction from this repository remains unverified.

## 繁體中文

從儲存庫根目錄開啟 Bash，將核對過雜湊的量測檔依清冊放到 DATA_ROOT 的相對位置，再於具備 NumPy、SciPy 的環境執行上方指令。此輪靜態核對參數，沒有重新建構資料。原鎖定訓練與評估入口繼續依賴密封拓樸、切分、收據、權重及預測。交付及 Canonical Level 1／2 已通過。Level 3 Lite 僅證實兩個指定模型的固定窗口數值，實際 GPU 放置與完整端到端重現仍未獲驗證。

