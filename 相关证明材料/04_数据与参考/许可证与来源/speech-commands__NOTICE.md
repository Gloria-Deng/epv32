# Speech Commands v0.02 数据归属

- 数据集：Google Speech Commands v0.02。
- 许可：Creative Commons Attribution 4.0 International（CC BY 4.0）。
- 许可全文：`CC-BY-4.0.txt`，来源 <https://creativecommons.org/licenses/by/4.0/legalcode.txt>。
- 数据集说明与下载入口：<https://arxiv.org/abs/1804.03209>，<https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz>。

本工程只使用 16 个 WAV 的功能回放样本，保留官方 validation/testing 文件划分；没有分发完整数据集。
样本被转换为确定性 INT8 特征与权重头，用于 KWS 的标量 C、EPV 与 Python 逐层一致性仿真。
这些转换属于修改，修改说明见 `03_实验与结果/results/bench/kws/model_card.json`；模型未训练，不宣称数据集精度。
