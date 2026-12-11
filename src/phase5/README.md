# Phase5 research code · 正式控制程式

[models.py](models.py) defines the five Phase5 architectures and the [locked layer inventory](locked/phase5_layers.csv). [train.py](train.py) and [phase5_eval.py](phase5_eval.py) are retained as source references. [common.py](common.py) binds them to their historical sealed layout and has a prior-stage integrity dependency outside this candidate. The historical training/evaluation path needs its original receipts and data/model artifacts. The candidate includes architecture references, the [locked protocol](../../protocol/README.md) and [aggregate results](../../results/README.md).

本輪只做靜態程式核對。正式執行仍依賴原封存、收據及資料隔離機制。

