# Canonical research code · 研究程式

- [Data builder](build_cwru_all_loads.py) accepts --fault-dir, --normal-dir and --output-dir. See the [data and reproduction guide](../../docs/reproduction/README.md).
- [Final ablation](final_protocol/run_final_ablation.py) is the archived research entry point. It derives the study root from its location and expects processed arrays and a separate writable output structure.
- [Frozen reproduction](final_protocol/inference_reproduction_and_sensitivity.py) and the analysis scripts expect existing checkpoints, saved splits and successive stage results. [Inner LOLO](final_protocol/train_inner_lolo_models.py) additionally expects the sealed Phase4C2A evidence; its resume logic must stay away from protected archives.

這些程式保留原始位元與研究規格。除資料建構指南及安全參數查核外，沒有把歷史入口改成可直接在本機候選版完整執行的流程。參閱[授權範圍](../../LICENSE_SCOPE.md)。

