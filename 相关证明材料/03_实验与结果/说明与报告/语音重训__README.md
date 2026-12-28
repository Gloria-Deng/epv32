# 03_实验与结果/experiments/语音重训

语音关键词模型的时序聚类、校准、重训与板端验证脚本。

- temporal_cluster.py、calibration_cluster.py：时序聚类与校准聚类分析。
- calibrate_search.py：阈值或参数搜索校准。
- prepare_temporal_result.py：整理时序结果。
- train.sh：语音模型训练入口。
- verify_board_kws.py：板端关键词识别结果核对。
