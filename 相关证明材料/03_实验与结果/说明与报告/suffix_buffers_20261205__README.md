# 连续 WAV 的词尾批量计算优化

15 ms 词尾模型在每个一秒窗上计算 30 段 Hann 窗频谱。250 ms 步长下相邻窗之间没有同起点的可复用频谱。此次保持取窗时刻、FFT 次数、频带范围、四种描述量、模型权重和触发条件。改用可复用数组直接填入已补零的双精度 FFT 输入，再在连续内存中计算所需 233 个频点的幅值平方。最后将能量按频点排列，保留原有频带求和顺序，从同一数组切片，免去每频带一次掩码取值。重合帧路径继续使用原有计算。八窗的 15 ms 配置使用约 1.80 MiB 可复用数组。实现（../../../../02_验证与工具/tools/kws_suffix.py） · 前一版实测（../suffix_stream_20261204/README.md） · NumPy 求和说明（https://numpy.org/doc/stable/reference/generated/numpy.sum.html）

在 PYNQ-Z2 的 Python 3.10.4、NumPy 1.21.5 上，以混噪录音前 512 窗、每批八窗交替测量四种布局。各方法的 FFT 输出、各频带双精度能量和量化词尾字节逐项相同。

| 方法 | 取帧乘窗 ms/窗 | FFT ms/窗 | 频带能量 ms/窗 | 词尾描述 ms/窗 | 合计 ms/窗 |
|---|---:|---:|---:|---:|---:|
| 原八窗实现 | 1.503 | 2.786 | 2.874 | 0.450 | 7.613 |
| 直接写按频点排列的功率数组 | 1.134 | 2.021 | 2.784 | 0.451 | 6.389 |
| 先连续写功率，再按频点排列 | 1.117 | 2.012 | 2.741 | 0.448 | 6.317 |
| 先计算后复制功率数组 | 1.129 | 2.026 | 2.980 | 0.446 | 6.581 |

采用的做法让这 512 窗的词尾计算减少 17.01%。FFT 加速来自直接读入已补零的缓冲区，FFT 调用和频点精度保持原值。实板分阶段耗时（board_batch_methods.txt） · 分阶段测量程序（measure_batch_methods.py）

电脑端用完整混噪录音和九场 AMI 阵列录音比较 73,455 窗。另对四种布局分别比较 15、125、240、250、400、1,000 ms 六种步长，每种 512 窗。最后验证了两份 48 kHz 双声道 24 位有效样本，窗口缩至 925 ms。总共比较 85,885 窗、2,748,320 个词尾特征字节，均与前一版相同。完整录音与步长（windows_all_inputs.txt） · 短窗与双声道（windows_short_inputs.txt） · 逐字节复现（compare_inputs.py）

## 完整录音实板对照

两版分别从独立解压目录运行。板上 ARM 提取特征，30.303 MHz 的 EPV32 执行十二类分类与触发。使用相同固件、权重、15 ms 词尾布局和 250 ms 步长。板内总时间包括文件读取、特征、分类、触发和输出。录音上传另计。板上逐窗输出（board_records.zip） · 计分与计时（board_comparison.csv） · 比较程序（compare_board.py）

| 录音 | 窗数 | 板内总时间 | ARM 特征时间 | 词尾计算时间 | 识别结果 |
|---|---:|---:|---:|---:|---|
| 原混噪录音，38 分 49 秒 | 9,313 | 174.751 → 161.370 s，−7.66% | 146.262 → 133.052 s | 73.951 → 60.328 s，−18.42% | 总命中 68 / 192，混噪 28 / 96，无目标段误触发 6 次、含目标词段额外触发 0 次 |
| Idiap `IS1009a.Array1-01`，约 14 分钟 | 3,352 | 63.143 → 58.536 s，−7.30% | 52.885 → 48.308 s | 26.788 → 21.909 s，−18.21% | 0 / 19，短词 0 / 4，误触发 2 次 |

两份录音合计 12,665 窗。全部 151,980 个分类分数、触发决定、窗口终点、预测类别和每窗 RISC-V 周期逐项相同，也逐窗通过电脑定点复算。两份 WAV 均各上传一次。原混噪录音两次上传分别用时 9.008 和 10.966 秒，Idiap 录音为 2.212 和 2.226 秒。按 AMI 人工标注计算 Idiap 无目标时段为 822.461 秒，误触发 8.75 次/小时。该会议复测衡量速度及结果一致性。逐场短词识别结果（../short_yes_20261204/README.md）

解压后将同一张图片、单条语音、同一张图片和连续 WAV 放入一个命令，依次返回 `deer`、`yes`、`deer`，两次图像的十类分数和 33,712 个周期相同。正式连续语音设置返回的一个窗口与电脑复算一致。包内 119 份 FPGA 配置和固件与前版逐字节相同。图片与语音交替提交（combined_board.txt）

## 复跑

前版使用《端侧神经网络加速芯片_高校赛道_分类层访存优化版_20261205.zip》。从前版和本版解压目录各执行一次，给输出文件分别取 `before` 和 `after` 名称。以下示例中的 `$credential` 引用本机已有的板卡登录文件。

```powershell
$wav = 'E:/codexproject/epv32_speech_events/test/continuous.wav'
$room = 'E:/codexproject/epv32_short_yes_20261204/audio/IS1009a.Array1-01.wav'
$out = 'E:/codexproject/suffix_replay'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$version = 'after'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay @($wav, $room) -SpeechProfile frication-15ms -OnDevice -VerifyDevice -Capture "$out/${version}_windows.txt" -CredentialPath $credential | Tee-Object "$out/${version}_board.txt"

$ami = 'E:/codexproject/epv32_completion_20261204/ami/ami_public_manual_1.6.2.zip'
python -B 03_实验与结果/results/bench/suffix_buffers_20261205/compare_board.py $out --manifest (Join-Path (Split-Path $wav) 'continuous_manifest.json') --annotations $ami --out "$out/board_comparison.csv"
```

