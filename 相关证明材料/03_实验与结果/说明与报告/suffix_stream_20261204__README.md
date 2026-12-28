# 连续 WAV 的词尾特征计算

同一块 PYNQ-Z2 全段回放 2,329 秒的混噪 WAV，15 ms 词尾配置的板上处理时间从 **186.110 秒降至 174.636 秒**，减少 6.17%。Windows 对照完整混噪录音和 AMI 九场会议共 **73,455 窗、2,350,560 个词尾字节**，与原逐窗计算全部相同。完整混噪录音还比较了每窗发往 FPGA 的 512 字节主特征和 32 字节词尾特征，合计 **5,066,272 字节**全部相同。完整录音电脑对照（windows_full.txt） · 录音和词尾模型来源（../short_yes_20261204/README.md）

## 采样位置与计算次数

16 kHz 下，15 ms 词尾每窗的 72 个时刻引用 30 段不同的 400 点采样，起点从窗内 7,440 点到 14,400 点，间隔 240 点。原单窗路径已经对 72 个引用去重。250 ms 音频步长对应 4,000 个采样，隔 3 窗才再次对齐到同一组起点，此时已向前 12,000 个采样，超过词尾起点的 6,960 点跨度。默认步长下两种实现均每窗做 30 次 FFT 和 120 次频带求和。主特征使用周期 Hamming 窗，词尾使用对称 Hann 窗，同一个采样起点也分别计算。

当步长让同起点的帧再次出现时，按采样相位复用上一窗已算出的频带能量，前部重合帧直接取已有结果，后部新增帧仍用原 512 点 FFT、频带定义和量化。其余 WAV 窗口每批最多 8 窗，用同一组 NumPy 调用提取特征。首窗单独处理，按原顺序送入 RISC-V 核。批内时间计入该批首窗的 `host_ms`，逐窗时差应结合该批合计用时阅读。词尾特征实现（../../../../02_验证与工具/tools/kws_suffix.py） · 板上 WAV 入口（../../../../02_验证与工具/flow/pynq_z2/run_edge_wav.py） · Google Research 的连续关键词特征实现（https://github.com/google-research/google-research/blob/master/kws_streaming/layers/speech_features.py）

| 15 ms 词尾布局的 WAV 步长 | 512 窗原 FFT 次数 → 现 FFT 次数 | 原频带求和 → 现频带求和 |
|---|---:|---:|
| 15 ms | 15,360 → 541 | 61,440 → 2,164 |
| 125 ms | 15,360 → 12,815 | 61,440 → 51,260 |
| 240 ms | 15,360 → 8,206 | 61,440 → 32,824 |
| 250、400、1,000 ms | 15,360 → 15,360 | 61,440 → 61,440 |

四种词尾布局分别在上述六种步长对照了 512 窗，共 393,216 字节。此外用 48 kHz 双声道 24 位有效样本的 WAV 检查缩短输入窗时的取帧边界，15 ms 词尾用 925 ms，其余三种用 955 ms，共 1,792 字节相同。另以确定性 PCM 比较了 316 窗的浮点带能量和量化字节，包括每次仅有一个新帧、跳过窗口和输入长度变化的情况，均逐值相同。四布局、步长与短窗比较（layout_steps.txt） · 短录音格式（../pcm_ext_20261204/README.md）

## Windows 特征耗时

Windows x64、Python 3.11.9、NumPy 2.4.6。每个文件交替计算两种实现。首窗用时包含各自的窗口常量构造，公共的 NumPy FFT 调用在计时前加载。后续数据按批次的计算时间除以窗数后统计。完整录音累计词尾计算用时从 29.281 秒降至 26.784 秒，减少 8.53%。

| 录音 | 窗数 | 首窗原用时 → 现用时 | 后续每窗中位数原用时 → 现用时 |
|---|---:|---:|---:|
| 完整混噪命令词 | 9,313 | 5.311 → 0.762 ms | 0.390 → 0.368 ms |
| Idiap IS1009a | 3,352 | 0.984 → 0.811 ms | 0.390 → 0.373 ms |
| 爱丁堡 ES2008b | 8,923 | 1.108 → 0.615 ms | 0.388 → 0.347 ms |
| TNO TS3007c | 9,677 | 1.076 → 0.643 ms | 0.374 → 0.335 ms |

## PYNQ-Z2 批大小选择

同一板卡和混噪 WAV 的前 512 窗交替比较，Python 3.10.4、NumPy 1.21.5。旧版在 8 窗对照中，后续每窗均值为 9.29 ms，第 95 百分位 9.39 ms，首窗 12.37 ms。新版批大小 1、2、4、8 时，后续每窗均值分别为 9.05、8.73、8.05、7.83 ms。8 窗时第 95 百分位为 7.98 ms，首窗 11.35 ms。各组逐字节核对 16,384 个词尾特征字节。板上四种批大小的测量（../system_delivery_20261204/suffix_batch_times.txt）

两次完整混噪回放均由 ARM 提取特征、同一 30.303 MHz RISC-V 核分类和触发。板上特征计算用时从 157.498 秒降至 146.361 秒，减少 7.07%。新版在词尾提取上耗时 74.149 秒，做了 279,390 次词尾 FFT、1,117,560 次频带求和，两次主特征均执行 232,846 次 FFT。板上处理计时从 WAV 开始读取后计入解码、特征和推理，WAV 上传另计。两次均逐窗与电脑参考比较 111,756 个分类分数、9,313 个触发决定，全部一致。命中 68 / 192，混噪命中 28 / 96，无目标段误触发 6 次，含目标段额外误触发 0 次。原版全段板上测量（../system_delivery_20261204/speech_before.txt） · 新版全段板上测量（../system_delivery_20261204/speech_after.txt） · 混噪录音计分（../system_delivery_20261204/speech_scores.json）

板上分阶段测量显示，每窗取帧和乘窗 1.50 ms，FFT 2.77 ms、计算频带能量 2.72 ms、计算并量化词尾描述量 0.45 ms。用两个线程调用同一 NumPy FFT 将 FFT 降至 2.49 ms，浮点频谱逐值相同。SciPy 双线程 FFT 降至 1.88 ms，在这 512 窗内量化字节相同，浮点频谱有差异。当前实现继续使用原 NumPy 运算。若继续降低同一步长的耗时，优先验证能否在保留双精度及求和顺序的情况下减少频谱和频带数组的中间搬运。Cortex-A9 的 NEON 向量指令仅支持单精度，双精度由 VFPv3 标量指令提供。板上分阶段测量（../system_delivery_20261204/suffix_components.txt） · Arm Cortex-A9 NEON 手册（https://documentation-service.arm.com/static/5f037dd4cafe527e86f5c2ff#page=18）

分阶段测量可在工程目录运行 `python -B 03_实验与结果/results/bench/suffix_stream_20261204/measure_fft_components.py $wav`。板上复跑时将此脚本复制至与 `kws_stream.py` 同一目录，用 PYNQ 的 Python 环境执行 `python3 -B measure_fft_components.py /path/to/continuous.wav`。512 窗分阶段对照程序（measure_fft_components.py）

## 复现

```powershell
python -B 02_验证与工具/tools/measure_kws_frontend.py $wav --compare-suffix frication_fast --windows 0
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechProfile frication-15ms -OnDevice -VerifyDevice -Capture $capture
```

对照程序中的 `--hop-ms`、`--input-ms` 分别指定步长和进入模型的音频长度，`--suffix-batch` 可比较不同批大小的耗时。板端输出词尾耗时、FFT 次数和频带求和次数，逐窗检查分类分数和触发决定时同时指定 `-VerifyDevice` 与 `-Capture`。原逐窗词尾入口 `window_suffix` 保留，供验证、训练和其他回放程序调用。电脑和 ARM 词尾对照程序（../../../../02_验证与工具/tools/measure_kws_frontend.py）

## 240 ms 步长候选

240 ms 对应向前 3,840 个采样，等于 8 帧主特征步长和 16 帧词尾步长。首窗后每个窗口只需新算 8 次主特征 FFT 和 16 次词尾 FFT。沿用同一 15 ms 词尾模型、同一主模型和同一组触发参数，每个步长均按自己的窗口终点重算特征、分类和触发。确认、冷却等参数仍按窗数计，因此改变步长也改变了这些参数对应的毫秒数。

完整混噪录音的窗口数由 9,313 增至 9,701，主特征 FFT 由 232,846 次降至 77,632 次，词尾 FFT 由 279,390 次降至 155,230 次，合计少做 54.54%。在 240 ms 相同终点比较逐窗和复用算法，共核对 5,277,344 个量化字节，全部相同。电脑复算共命中 64 / 192，原步长为 68 / 192。混噪命中由 28 / 96 降至 24 / 96。无目标段误触发从 6 次增到 9 次，含目标词段额外触发从 0 次增到 1 次。240 ms 保留为独立试验，正常运行使用 250 ms。

| 房间 | 目标词 | 250 ms 命中 / 误触发 | 240 ms 命中 / 误触发 |
|---|---:|---:|---:|
| Idiap | 46 | 0 / 10 | 1 / 12 |
| 爱丁堡 | 9 | 0 / 2 | 0 / 2 |
| TNO | 50 | 1 / 2 | 1 / 0 |
| 合计 | 105 | 1 / 14 | 2 / 14 |

两种步长均未触发 20 个短促目标词。250 ms 的逐房间电脑结果与原实板记录一致。两种步长逐场计分与 FFT 次数（hop_comparison.csv） · 250 ms 原实板计分（../short_yes_20261204/meeting_board_by_room.csv）

同一 PYNQ-Z2 用 240 ms 处理完整混噪录音耗时 156.978 秒，较 250 ms 新实现少用 17.658 秒（10.11%）。特征提取耗时 126.828 秒，其中词尾 70.529 秒。板上 9,701 窗的 116,412 个分类分数和全部触发决定与对应步长的电脑参考一致。两种步长在整段各触发 74 次，按标注计分的命中与误触发情况见上文。240 ms 完整实板测量（../system_delivery_20261204/speech_240.txt） · 240 ms 混噪实板计分（../system_delivery_20261204/scores_240.json）

构建仅重新编译板上的事件程序。复制既有 FPGA 配置和随附文件，然后替换 `kws_events.bin`。权重文件、FPGA 比特流及硬件描述均与原版逐字节相同，触发配置只改 `hop_ms`。

```powershell
$dst = 'E:/codexproject/epv32_suffix_stream_20261204/hop240'
$frozen = '03_实验与结果/results/bench/short_yes_20261204/frozen_models/frication_fast'
New-Item -ItemType Directory -Force -Path "$dst/bundle","$dst/overlay" | Out-Null
Copy-Item -Path "$frozen/*" -Destination "$dst/bundle"
Copy-Item -Path '03_实验与结果/results/pynq_z2/speech_frication_30mhz/*' -Destination "$dst/overlay"
$profile = "$dst/bundle/trigger_profile.json"
(Get-Content -Raw $profile).Replace('"hop_ms": 250','"hop_ms": 240') | Set-Content -Encoding utf8NoBOM $profile
python -B 02_验证与工具/tools/train_kws.py export --bundle "$dst/bundle" --out "$dst/weights"
python -B 02_验证与工具/flow/pynq_z2/build.py --prepare-only --kws "$dst/weights" --kws-sliding-first --clock-mhz 30 --kws-trigger-profile $profile --out "$dst/build"
Copy-Item -LiteralPath "$dst/build/src/firmware.bin" -Destination "$dst/overlay/kws_events.bin"
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice -Capture "$dst/board_windows.txt" -OverlayDirectory "$dst/overlay" -SpeechBundle "$dst/bundle"
```

电脑复算使用 同一九场会议清单（../short_yes_20261204/meeting_plan.json）。`$ami` 和 `$icsi` 指向原注释 ZIP，`$audio` 指向会议录音文件夹，`$command` 指向完整混噪录音与时标文件所在目录。

```powershell
python -B 02_验证与工具/tools/measure_kws_hop.py --ami $ami --icsi $icsi --meeting-plan 03_实验与结果/results/bench/short_yes_20261204/meeting_plan.json --audio $audio --bundle "$dst/bundle" --command-test $command --out 03_实验与结果/results/bench/suffix_stream_20261204
```
