# CWRU data acquisition · 資料取得

Download the 40 drive-end MAT recordings from CWRU. Use [official_sources.csv](official_sources.csv) to verify each SHA-256 and place the file at its project-relative path. The field drive_end_variable identifies the expected signal. Keep the historical directory spelling 48k Drive End Bearking Fault Data.

See the [data-build command](../docs/reproduction/README.md) and [data builder](../src/canonical/build_cwru_all_loads.py). The historical protocol used 1,024-point windows, 128-point candidate stride, 460 retained windows per class/load, four loads and a separate blocked split. The selected nominal coordinate is 48 kHz. The measured DAQ clock remains unknown, and recording 177 has a documented signal-quality limitation.

原始檔由官方取得，依清冊逐一核對雜湊、相對路徑及 DE 欄位。四個資料集由建構程式寫至獨立輸出目錄，封存的正式切分仍另行管理。

[Official data index](https://engineering.case.edu/bearingdatacenter/download-data-file) · [48 kHz drive-end](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) · [Normal baseline](https://engineering.case.edu/bearingdatacenter/normal-baseline-data)

