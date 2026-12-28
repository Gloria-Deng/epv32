# 端侧神经网络加速芯片 · 连续音频与卷积优化版

在 PYNQ-Z2 上，10×10 图像首层一次计算四个相邻位置。固定权重和镜像阈值 8，在一万张官方测试图上，正确数均为 6,136，平均板内用时由 2.0390 降至 1.7714 ms。本版均衡档使用从训练及验证图选择的阈值 10，官方测试认对 6,140 张，平均 1.8651 ms。单条及连续语音沿用上一工程版的权重和触发参数。首层实现（../image_first_20261204/README.md） · 同阈值实测（image_high_after.txt） · 均衡档实测（image_high_margin10.txt）

## 图像计算与正确率

| 同一万张 CIFAR-10 图像 | 正确数 | 镜像复算张数 | 平均板内用时 | 第 95 百分位周期 |
|---|---:|---:|---:|---:|
| 原首层，阈值 8 | 6,136 | 4,679 | 2.0390 ms | 84,660 |
| 新首层，阈值 8 | 6,136 | 4,679 | 1.7714 ms | 73,612 |
| 新首层，阈值 10，本版均衡档 | 6,140 | 5,437 | 1.8651 ms | 73,612 |

新循环以四个横向像素为一组，使同一组权重服务四个位置。对照与新版的独立核内逐层测量中，首层中位数由 **19,847 降到 14,320 周期**，第二层均为 18,646 周期。完整常驻请求采用另一套链接布局。阈值为 8 时，每张单遍请求都省 5,524 周期，每张双遍请求都省 11,048 周期。首遍分数、最终分数、预测类别与复算决定一万张逐张相等。常驻程序从 20,960 增到 21,000 字节，可用栈由 21,588 变为 21,548 字节。原逐层实测（image_layers_control.csv） · 新逐层实测（image_layers_after.csv） · 常驻程序内存分配（../../pynq_z2/resident_30mhz/resident_memory.txt）

用首遍最高分和第二名的分差决定是否镜像。先用 2,048 张训练校准图和 4,000 张固定验证图按相同的平均周期预算比较全部不同的分差。在符合预算的设置中，先选认对最多的，再选耗时更低的。阈值 10 在验证集认对 2,494 张，阈值 8 认对 2,492 张。选定后才复测官方测试集，改对 18 张、改错 14 张，净增 4 张。训练与验证选择（image_calibration.csv） · 阈值 8 逐图（image_high_after.csv） · 阈值 10 逐图（image_high_margin10.csv）

另用研究者独立采集的 CIFAR-10.1 v6 测这两个预先固定的阈值。2,000 张图片中，两种都认对 **966 张（48.30%）**。阈值 10 相对 8 改对 2 张，也改错 2 张，平均板内用时由 1.8722 增至 1.9711 ms。官方测试多出的 4 张在这批图片上没有形成净收益。入口可直接读取作者发布的 `cifar10.1_v6_data.npy` 及同目录的 `cifar10.1_v6_labels.npy`。原始数组和普通 PNG 输入使用同一套像素缩放及量化。阈值 8 实板结果（independent_image_8.txt） · 阈值 10 实板结果（independent_image_10.txt） · 数据作者发布页（https://github.com/modestyachts/CIFAR-10.1）

## 连续录音

**多采样率和双声道。** 现在按一秒读取整数 PCM。对非 16 kHz 文件，先将声道平均，在块的两端读入滤波所需的相邻采样，并保持相同的重采样相位。每块仅输出自己的时间区间。桌面比较包含 8、16、22.05、32、44.1、48、96 kHz 以及 8、16、24、32 位整数 PCM。逐个检查输出采样、各窗口和单文件特征，均与整段转换一致。读取实现（../../../../02_验证与工具/tools/kws_data.py） · 格式实测（audio_formats.txt） · SciPy 多相重采样（https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html）

| PYNQ-Z2 读取 48 kHz 双声道 24 位录音 | 整段读入的峰值 | 分块读入的峰值 |
|---|---:|---:|
| 12.373 秒 | 39.65 MiB | 3.94 MiB |
| 60.373 秒 | 193.46 MiB | 3.94 MiB |
| 120.373 秒 | — | 3.94 MiB |

表中是导入依赖后由 Python 分配跟踪记录的音频读取峰值。60.373 秒的 965,968 个输出采样全部相同。120.373 秒录音走普通设备端识别入口后，478 窗的 5,736 个分类分数及全部触发与电脑复算一致。这些文件取自 AMI EN2001b 的同一时段，将耳麦和阵列作为左右声道后转换为指定格式，用于核对读入方式。板上内存比较（arm_wav_reader.txt） · 48 kHz 设备端逐窗复算（format_48k_board.txt） · 44.1 kHz 设备端逐窗复算（format_44100_board.txt）

**重合帧复用。** 每 250 ms 处理一秒录音。相邻窗的内部帧相位不同，每隔三窗有七帧落在完全相同的采样位置，可以直接复用。分位数降噪和整窗均值仍对当前窗重新计算。192 窗交替实测，原频带加降噪时 ARM 特征处理中位数从 **10.3583 降到 7.6366 ms**。2,329.181 秒整段录音实际计算 232,846 次 FFT，原实现为 298,016 次。板上完整处理用时 100.39 秒，分类分数和触发决定与电脑逐窗复算一致，检出 68 / 192 个目标词，无目标时段误触发 6 次。ARM 四种设置实测（arm_overlap.txt） · 整段耗时（speech_long_board.txt） · 按词位计分（speech_metrics.json）

## 真实会议与下一个模型

原三场 AMI 会议中有 53 个标注 `yes`。耳麦有 29 个词至少一窗分类第一，阵列有 28 个，两路各有 48 个词曾进入前三。现用触发分达到要求的分别只有 3 个和 2 个，全部触发。新试的三窗线性触发分在耳麦上多命中 4 个，同时多误触发 54 次。在开发会议穷举了 190 个整数阈值，有 87 个满足两路误触发上限，但其中最高命中仍低于现用配置。本版继续采用原连续语音模型。下一步在池化前保留更多短时发音信息，先在开发会议按同一误触发预算选候选。会话训练与逐词诊断（../decision_20261204/README.md） · 原三场逐场结果（../decision_20261204/test_diagnosis.csv）

在此前未参与训练或选参数的 IN1007 会议上，正式固件完整处理两份原始 WAV，每路 9,642 窗。按官方词位计分，耳麦和桌面阵列都是 **0 / 15**，无目标段分别误触发 5 次和 2 次。两路录到同一场约 40 分钟的会议。所有分类分数、触发决定及词位匹配均与电脑复算一致。可用下文的 `score-board` 命令把硬件输出直接对应到每个词。耳麦逐词（in1007_headset_words.json） · 阵列逐词（in1007_array_words.json） · 五份 WAV 的逐窗核对汇总（audio_board_totals.csv）

## 正常输入与源码重建

| 四档各处理同一万张 CIFAR-10 图片 | 正确数 | 平均板内用时 |
|---|---:|---:|
| 8×8 快速档（final_mode_8_fast.txt） | 5,848 | 1.1054 ms |
| 8×8 均衡档（final_mode_8_balanced.txt） | 5,908 | 1.4218 ms |
| 10×10 标准档（final_mode_10_standard.txt） | 6,072 | 1.4705 ms |
| 10×10 均衡档（image_high_margin10.txt） | 6,140 | 1.8651 ms |

常驻程序按图片、短语音、图片的顺序返回 `deer → yes → deer`。普通语音仍认对 3,668 / 4,890 条，58,680 个分数与电脑逐项一致。交替输入与短语音全集（files_and_speech.txt）

从单独解压的源码重新生成 FPGA 电路和五份固件。五份程序与交付版逐字节相同，FPGA 配置的 4,045,516 个有效字节一致。30.303 MHz 时建立余量 1.961 ns、保持余量 0.046 ns，使用 12,859 个 LUT、4,079 个寄存器、13 个块 RAM 和 20 个 DSP。处理器通过 66 项 RISC-V 指令测试，自定义指令的 386 项参考检查和 19 种编码核对均通过，AutoTile 的 29 项测试通过。独立重建（rebuild.txt） · RISC-V 指令（riscv.txt） · 自定义指令（instruction_reference.txt） · AutoTile（autotile_tests.txt）

将重新生成的电路和固件装到 PYNQ-Z2，从交付包的一条命令连续处理图片、短语音、图片、44.1 kHz 双声道录音和 CIFAR-10.1 全集。前三个结果为 `deer → yes → deer`。录音共 46 窗，552 个分数和 46 次触发判断与独立复算一致，触发一次。2,000 张图片仍认对 966 张，逐张类别、分数、镜像选择和芯片周期均与此前板上结果一致。重建后实板输出（rebuilt_entry.txt）

## 运行和重建

在解压目录运行。若工程位于另一处，用 `-CredentialPath` 选择原有板卡登录文件。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath 'demo/pynq_z2/deer_test26.png'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice -Capture ./windows.txt
python -B 02_验证与工具/tools/measure_kws_wav_input.py $wav
& ./02_验证与工具/tools/build_shared_inference.ps1 -BoardFiles $boardFiles -OutputDirectory $out
```

将 `$wav` 指向待测音频，`$boardFiles` 指向 PYNQ-Z2 的板卡定义，`$out` 为新的构建目录。单独复现固定阈值 8 时，构建参数使用 `-Image10BalancedMargin 8`。若还要使用上代首层，另加 `-Image10Kernel wide`。原图、语音和开源输入的具体复跑方式见对应项目页。首层成对构建命令（../image_first_20261204/README.md） · 公开 AMI 录音与转写（https://groups.inf.ed.ac.uk/ami/download/）

下面的 `$data` 指向作者发布的 CIFAR-10.1 图像数组，`$ami` 指向 AMI 官方音频与转写所在目录。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $data -ImageResults ./independent_images.csv
python -B 02_验证与工具/tools/kws_conversation.py score-board --annotations "$ami/ami_public_manual_1.6.2.zip" --wav "$ami/IN1007.Mix-Headset.wav" --capture 03_实验与结果/results/bench/streaming_system_20261204/in1007_headset_windows.txt --out ./meeting_words.json
```
