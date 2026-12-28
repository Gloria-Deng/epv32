# EPV32 KWS 可交付报告

来源：Speech Commands v0.02（Pete Warden/Google Brain），CC BY 4.0；官方划分由 validation_list/testing_list 确定。本机仅从官方 mini ZIP 按 Range 取 16 个 WAV，非官方划分。
URL：https://arxiv.org/abs/1804.03209 ；https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz ；https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip ；https://creativecommons.org/licenses/by/4.0/

文件：tools/{kws_data,kws_model,train_kws,kws_replay,kws_autotile_check,kws_archive}.py、sw/kws/、results/bench/kws/（INT8 weights/scale/shift/multiplier、样本、逐层输出、AutoTile JSON、模型卡、benchmark）。
复跑仿真用 `python 02_验证与工具/flow/run_kws.py --max-cyc 50000000`。生成报告用 `python 02_验证与工具/tools/kws_archive.py`。训练与完整评测入口见 `02_验证与工具/tools/train_kws.py`。

仿真中 16 条录音的标量 C 与 EPV 输出逐层一致，合计从 14,649,152 降到 3,038,464 周期，提速 4.821 倍。INT8 权重占 1568 字节。该组未训练权重识别正确 2/16 条，用于数值比较。

PYNQ-Z2 的 WAV 重放与分段计时见[板卡使用说明](../../../02_验证与工具/flow/pynq_z2/README.md)。全测试集准确率由训练后的权重评测，长时连续音频另外测量误触发和漏检。

复核原 VMAC4 算例后，第 0 组的两次部分和为 10 和 232，正确结果为 242。同步片上存储仿真读回四组结果 242、178、178、242，与标量计算一致。[复核结果](../bench/kws/vmac4_reference_check.txt)
