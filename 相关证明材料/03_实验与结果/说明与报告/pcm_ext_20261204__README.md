# 扩展 PCM WAV 录音读取

Windows Python 3.11 原先在读取 `WAVE_FORMAT_EXTENSIBLE` 录音时返回 `unknown format: 65534`。单文件推理、连续识别、训练和会议评分现共用扩展 PCM 读取入口，支持 16、24、32 位整数容器。有效位宽小于容器位宽时，按高位对齐的样本值缩放。多声道仍按平均值转成单声道，连续录音仍按块读取和重采样。浮点 WAV 返回 `floating-point WAV is unsupported; use integer PCM`。共用读取（../../../../02_验证与工具/tools/kws_data.py） · 连续识别（../../../../02_验证与工具/flow/pynq_z2/kws_stream.py） · 微软格式规范（https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ksmedia/ns-ksmedia-waveformatextensible） · Python wave 文档（https://docs.python.org/3.12/library/wave.html）

## Windows 实测

选用 Speech Commands 的真人 `yes/004ae714_nohash_0.wav`，在一段 4.393 秒录音中放入三次。扩展 WAV 文件在格式块前后包含奇数长度的 `JUNK` 及带标题的 `LIST`。每种格式和对应的普通 PCM 对照具有相同的采样值。用 libsndfile 1.2.2 和 SciPy 1.17.1 单独解码，两个读法得到的样本与工程读法逐个相同。Speech Commands 数据来源（https://www.tensorflow.org/tutorials/audio/simple_audio） · CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）

| 采样率 | 声道数 | 容器／有效位 | 一致样本 | 一致窗口 | 一致分类分数 |
|---|---:|---:|---:|---:|---:|
| 16 kHz | 1 | 16／16 | 70,281 | 14 | 168 |
| 48 kHz | 2 | 24／24 | 70,281 | 14 | 168 |
| 48 kHz | 2 | 24／20 | 70,281 | 14 | 168 |
| 48 kHz | 2 | 32／24 | 70,281 | 14 | 168 |
| 48 kHz | 3 | 32／32 | 70,281 | 14 | 168 |

- 窗长 1 秒，步长 250 ms。每种格式的首窗特征都与对应的普通 PCM 一致。分类分数用随项目保存的 `wuzhen_50487971_pool2` 权重计算。
- 随项目保存的 17 份普通 WAV 也逐一与原读取入口比较，格式信息、按块解码结果及首窗特征全部一致。
- `train_kws.py train --local` 实际读取了扩展 PCM 的训练样本和验证样本，完成一轮训练。背景评分入口 `eval_kws_background.py` 实际读取扩展 PCM，完成原声和流水声两组评分。
- 用已有的 IN1007 耳麦板端输出做会议评分，把原始 PCM 录音的音频数据原样存入扩展 WAV 后再次评分。两次的 9,642 窗及逐词结果完全一致，均为 15 个目标词、检出 0 个、额外触发 5 次。

PYNQ-Z2 已从正式推理入口处理扩展和普通两份 48 kHz 双声道录音。每份 14 窗、168 个分类分数与电脑完全相同，均在 2,500 和 4,000 ms 触发。随包样本（yes_ext_24in32_stereo_48k.wav） · 板上扩展 WAV 与普通 WAV 对照（../application_20261204/README.md#常见录音格式）

在解压目录用以下命令逐样本核对分块、整段和首窗的读入结果。核对程序（../../../../02_验证与工具/tools/measure_kws_wav_input.py）

```powershell
python -B 02_验证与工具/tools/measure_kws_wav_input.py 03_实验与结果/results/bench/pcm_ext_20261204/yes_ext_24in32_stereo_48k.wav
```
