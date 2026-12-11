# Phase5 protocol · 正式控制協定

Read the [historical locked protocol](PHASE5_LOCKED_PROTOCOL.md) and fixed [task](locked/tasks.csv), [architecture](locked/phase5_layers.csv), [parameter matching](locked/phase5_pair_matching.csv) and [fusion pairing](locked/phase5_prediction_pairing.csv) tables. The protocol preserves the preparation-stage status at the time it was locked. The later formal closeout is represented by the [accepted aggregate results](../results/README.md).

保存的鎖定協定原樣標示鎖定當時的準備狀態。正式研究後續已結案。五種架構、四個外層負載及五種子共 100 次訓練，先在每個負載內平均種子，再對四負載等權平均。Balanced Nonoverlap Macro-F1 為主要指標。固定融合不使用外層測試成績選權。私有歷史 LOCK.json 與執行收據保留在正式封存。

