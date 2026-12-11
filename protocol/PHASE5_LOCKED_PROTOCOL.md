# Phase5 最小充分方案正式協定

狀態 **PHASE5_PREPARATION_ONLY**。鎖定 A_RR、A_FF、A_RF、B102_FF、B220_F 五種架構。每種固定四個 outer loads 與 seeds 1、7、21、42、123，合計 100 次正式 fit。完整方案額外五種架構不在訓練清冊。Phase4C2C 維持 EVALUATION_PASS_EXPLORATORY。研究不根據外層結果調架構、超參數或選擇模型。

## 架構與比較

各分支依原設計使用 Conv1D kernels 7、5、3、3，stride 1、same、ReLU、bias。前三卷積後用 valid MaxPool size／stride 2，再 GAP。Raw 為 1024×1，FFT-DC 為 513×1；單支的 GAP 直接入 head，雙支按固定分支順序串接。RR 及 FF 使用相同輸入陣列的兩個獨立 Keras Input、Conv、Pool、GAP 層與獨立參數；預設 GlorotUniform kernel、Zeros bias，串接後 Dense／Dropout；各模型以固定逐模型 seed 初始化，兩分支不共享變數。原十類及 softmax 順序保留。

| 模型 | 分支／寬度 | Head（Dropout） | 可訓練＝總參數 | Conv／Dense MACs／窗 |
| --- | --- | --- | ---: | ---: |
| A_RR | Raw+Raw，28–56–112–112 | 256 (.40) →128 (.30) →10 | 221370 | 27788544 |
| A_FF | FFT-DC+FFT-DC，同 A_RR | 同上 | 221370 | 13940360 |
| A_RF | Raw+FFT-DC，同 A_RR | 同上 | 221370 | 20864452 |
| B102_FF | FFT-DC+FFT-DC，21–42–84–82 | 128 (.40) →64 (.30) →10 | 102094 | 7793062 |
| B220_F | FFT-DC，48–96–192–200 | 128 (.40) →10 | 221426 | 20548176 |

所有架構 GAP 前每分支局部感受野為 46 個輸入座標、步距 8。Raw 的單位是樣本，FFT 的單位是頻率 bins，二者無法直接換算。MACs 含 Conv 和 Dense kernel 運算，未納入偏置加法、池化、FFT、激活、GAP 或訓練 backward。固定 A 的三組兩兩比較，B 的低預算 102346（原 FFT-only DC）與 102094 差 0.247%，高預算 221426 與 221370 差 0.0253%，分母用較小模型。容量匹配仍有 MACs、輸入長度、表徵或 head 深度差異，不能識別所有混淆因素。

## 原協定與資料隔離

唯一正式來源為密封整合專案。沿用原四份 NPZ、官方 48 kHz 文件座標、Raw 逐窗正規化、FFT 去 DC 後 magnitude／log1p／逐窗標準化及原全域 blocked split。逐 fold 切分呼叫歷史 `build_split_for_training_loads` 與 `verify_global_split`，並逐鍵對齊全域清冊、核對未包含 outer。訓練／工程 pilot 只有三個允許負載可進入資料 loader。全來源完整性掃描可讀取檔案雜湊，outer 視窗、標籤和預測不進入訓練或 pilot 的資料陣列。FFT 與 Raw 直接使用密封原始前處理；原程式將全部允許來源前處理後再切 train／val；新雙支按相同順序分別切片。

原 `compile_model` 實際使用 Adam learning rate .001、sparse categorical cross-entropy 及 accuracy。原 `make_callbacks` 原樣呼叫，順序為 EarlyStopping（val_loss、8、restore best）、ReduceLROnPlateau（val_loss、3、.5、min_lr 1e-6）、ModelCheckpoint（val_loss、save_best_only、儲存完整 Keras 模型、每 epoch），其他預設值由固定 Keras 版本提供。batch 64、shuffle=True、最多 50 epochs。逐模型先 clear session，再執行原 `set_seed`（Python、NumPy、Keras）。沿用相同 WSL／TF、CUDA、cuDNN、RTX 3080 與確定性 op 設定。增加的時間記錄 callback 只記錄執行秒數與檢查有限 loss。

## 階段及失敗恢復

1. **CPU** 以五個真實 Keras 架構對靜態每層清冊、實體可訓練變數及儲存／重載做核對；各外層以實際原 split builder 驗證三負載隔離。
2. **工程 pilot** 固定 Outer 0、seed 1，五種架構各 2 epochs，run `phase5_engineering_v1`。只有 train／val，重載 checkpoint 後只以四筆 validation 例檢查有限機率；記錄 loss、每 epoch 時間、VRAM peak、GPU／CUDA／cuDNN 及 SHA-256。pilot 短跑不得計入正式 100 fit。五組完整收據及來源保護通過後才可另行核准正式訓練。
3. **正式訓練** run `phase5_formal_v1`，以核准 pilot seal SHA-256 啟動。每任務以獨立 attempt 儲存 best.keras、history、config、split／audit、runtime、COMPLETE。resume 僅略過完整且重新驗證的 checkpoint。任何殘留 attempt 停止流程；如核准重試該 task，新建下一個 attempt，舊 checkpoint、FAIL、部分紀錄完整保留。訓練程序鎖防止並行寫。100 個全數完成後封存訓練收據，封存後拒絕重跑同 run。
4. **外層評估** 接受獨立審核的 `TRAIN_SEAL.json` SHA-256 才讀 outer。使用凍結 best checkpoint，保留逐窗鍵及機率、原三種子集合、十類指標、混淆、錄音、比較及實際訓練元資料。主要指標是 Balanced Nonoverlap 外層 Macro-F1，先對同負載的五個 seeds 等權平均，再對四負載平均。
5. **C 固定兩模型控制** 同樣在訓練封存後另行核准。沿用原 `phase5_prediction_pairing.csv` 的 80 配置，seed 按 1→7→21→42→123→1。FFT/FFT、Raw/Raw、FFT 錨點／Raw partner 與 Raw 錨點／FFT partner 各 20。使用已驗收 Phase1C Raw-only／FFT-only DC 40 組，模型各 102346 參數，float32 `.5*a+.5*b`，類別依固定順序 argmax。保存所有策略機率、同模態對異模態差、正錯轉移及互補性。既有 FFT-only DC＋Raw+FFT DC 結果屬前階段不同設計。C 無額外 checkpoint、權重搜尋或重新訓練。
6. **最終聚合** 必須以兩份獨立結果收據 SHA-256 放行。重新核對逐窗預測、正式指標及配對計數後才產出等負載結果。以探索性研究語言呈現，不用單一窗、重複 seed 或同錄音作獨立實驗個體。

保留 REVIEW_REQUIRED、六項 Audit WARNING、各歷史 UNKNOWN 及 177 號錄音品質限制。研究為已觀察四個外層負載上的探索性控制。新增資料限 C 槽；每個真實執行階段前後核對原密封、160 模型、Nested LOLO、Phase4C2C、兩次 FAIL、ABCD 和原結案清冊。任何驗收失敗先保留原結果及退出碼。

