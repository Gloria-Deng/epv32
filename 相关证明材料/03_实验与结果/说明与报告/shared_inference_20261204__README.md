# EPV32 共享 FPGA 图像与语音工程

一份 PYNQ-Z2 配置连接同一个 EPV32 核和 48 KiB 程序存储。ARM 在核心复位期间更换裸机程序和权重，随后使用相应的推理入口。8×8 图像适合低延迟输入，10×10 提高分类准确率，关键词识别可与任一图像模式交替运行。

## 图像模式

主机上传一次 RGB 像素并提交图片编号。RISC-V 计算第一、第二名的分差，必要时在片内反向读取每行像素再计算一次。两次同类分数以 16 位整数相加。芯片返回图片编号、执行次数、第一遍分数、最终分数和周期。单次模式在同一配置上选择。阈值分别为 8×8 的 2 和 10×10 的 3。图像固件（../../../../01_设计源码/sw/bench/board_demo.c） · 板上接口（../../../../02_验证与工具/flow/pynq_z2/run_epv32.py） · 10×10 的训练和校准（../cifar10x10_20261204/README.md）

| CIFAR-10 全部 10,000 张 | 单次正确数 | 自适应正确数 | 算两遍 | 板内一次 / 两次 | 按实际次数平均 |
|---|---:|---:|---:|---:|---:|
| 8×8 | 5,699 | 5,848 | 1,981 张 | 27,855 / 56,525 周期 | 1.107 ms |
| 10×10 | 5,943 | 6,072 | 2,245 张 | 60,025 / 121,351 周期 | 2.435 ms |

8×8 的每张编号、原图分数、镜像分数、最终分数和复算选择均与原主机决定复算的实板结果相同。两种尺寸的实际板上响应也逐张与各自的独立整数计算相同。周期中位数从固件收到请求计到写完结果，包含决定是否复算和片内复制。每批发送 32 张、开启整数对照时，完整测试分别用 26.046 秒和 41.107 秒。8×8 逐图结果（firmware_adaptive.csv） · 10×10 逐图结果（firmware_adaptive10.csv）

对相同的前 1,000 张图，ARM 按连续地址读回结果后的吞吐如下。等待时间从电脑提交本批指令计到收到对应结果。每批 16 张达到 32 张吞吐的 98%，第 95 百分位等待为 39.0 ms，32 张时为 75.9 ms。单图交互按张发送，批量评测可从 16 张开始。逐批测量（image_batch_summary.csv）

| 每批张数 | 张/秒 |
|---:|---:|
| 1 | 251.20 |
| 4 | 334.94 |
| 8 | 367.74 |
| 16 | 375.40 |
| 32 | 382.75 |

旧主机复算方式对这 1,000 张发出 1,219 次板卡请求。采用固件复算后为 1,000 次。每次提交一张时，吞吐从 236.46 提至 251.20 张/秒。每次发送 32 张时，从 359.01 提至 382.75 张/秒。共享固件的 ARM 读回时间从逐个调用读寄存器时约 0.33 ms 降至连续读取时约 0.10 ms。逐层计数合并统计所有向量访存，图像继续采用已有的寄存器复用和片上存储。原方式单张（previous_host_1.txt） · 原方式批量（previous_host_32.txt）

## 关键词识别

首层三点卷积按输出通道加载三个权重向量，再轮换保存相邻输入帧的三个向量寄存器。相邻输出只需再读进一个新帧。四个通道一起做整数缩放和激活。构建语音固件时默认采用这套实现，可用 `--no-kws-sliding-first` 比较同权重的原卷积。语音计算（../../../../01_设计源码/sw/kws/kws_runtime.c）

| 同权重，25 MHz | 原实现 | 窗口复用 | 变化 |
|---|---:|---:|---:|
| 首层周期 | 48,534 | 11,612 | 减少 76.07% |
| 整网周期 | 75,739 | 38,819 | 减少 48.75% |
| 整网用时 | 3.030 ms | 1.553 ms | 减少 1.477 ms |
| 裸机固件 | 21,276 B | 21,388 B | 增加 112 B |

Speech Commands v0.02 官方 4,890 条录音识别对 3,668 条。58,680 个分数均与重新从 WAV 计算的整数参考相同，各层与板上的标量实现一致。逐条测量（kws_full.txt） · 完整校对（kws_verified.json）

### 背景对关键词的影响

官方训练、验证和保留测试名单按说话人分开，分别为 2,112、256、250 人。验证集上的原始录音常把 `no` 和 `go` 判成 `down`。在 12 dB 水声、洗碗声和白噪声对照下，误判集中在把 `off` 和 `on` 当成静音。水声样本保留给验证。两次对照从同一权重继续训练 4 个周期，只有一组在一半训练录音上混合 8–20 dB 的背景声。原模型逐类对照（kws_original_background.csv） · 两个候选逐类对照（kws_model_comparison.csv）

| 权重 | 原始验证录音 | 水声验证录音 | 连续回放目标命中 | 每小时误触发 | 中位触发延迟 |
|---|---:|---:|---:|---:|---:|
| 发布模型 | 5,783 / 10,102 | 5,191 / 10,102 | 36 / 64 | 27.88 | 1,000 ms |
| 原录音继续训练 | 7,352 / 10,102 | 6,283 / 10,102 | 36 / 64 | 17.42 | 1,250 ms |
| 混合背景继续训练 | 6,399 / 10,102 | 5,405 / 10,102 | 7 / 64 | 0 | 1,250 ms |

保留发布权重。混噪候选在连续音频中漏掉大量目标词，原录音继续训练的候选在官方整套录音上只有 54.40% 的整数准确率。发布权重另提供一套从验证录音确定的触发设置，在 1,225 秒的官方录音拼接回放中，目标命中仍为 36 / 64、延迟仍为 1,000 ms，负样本段误触发从 8 次降到 5 次。用 25 MHz 配置实板复放 4,897 个时间窗，58,764 个分数均与独立整数计算一致。模型对照（kws_model_comparison.txt） · 验证集选出的触发设置（kws_calibrated_trigger.json） · 连续回放实测（kws_continuous_board_metrics.json）

## FPGA 占用和存储

共享配置的布线后建立和保持裕量分别为 1.872 ns 和 0.039 ns。板上测量使用 30.303 MHz。配置使用 12,684 个 LUT、4,081 个寄存器、13 个块 RAM 单元和 20 个 DSP。与原 8×8 专用配置相比，多用 103 个 LUT，其余三项数量相同。布局报告（../../pynq_z2/shared_30mhz/utilization_placed.rpt） · 布线后时序（../../pynq_z2/shared_30mhz/timing_summary_routed.rpt）

相同的 PYNQ-Z2 上，旧方案交替加载两份 FPGA 配置，板端加载中位数为切到图像 169 ms、切到语音 980 ms。共享配置先保持 RISC-V 复位，再由 ARM 写入目标固件字节，最后由 RISC-V 启动程序清除其未初始化数据。切到 8×8 的 3 次测量为 35.40–35.62 ms，切到 10×10 为 38.87–39.70 ms，切到语音的 4 次测量为 26.45–26.75 ms。图片和 WAV 交替提交，重复输入返回相同分数。相同语音固件在原 25 MHz 专用配置与 30.303 MHz 共享配置都用 38,819 周期。原配置的切换测量（original_fpga_switch.txt） · 共享配置交替运行 8×8（shared_switch_exact_8.txt） · 共享配置交替运行 10×10（shared_switch_exact_10.txt）

| 裸机程序 | 固件 | 未初始化静态数据 | 输入预留区 | 可供栈使用 |
|---|---:|---:|---:|---:|
| 8×8 图像 | 28,452 B | 5,576 B | 512 B | 14,612 B |
| 10×10 图像 | 30,976 B | 9,220 B | 512 B | 8,444 B |
| 关键词 | 21,388 B | 6,352 B | 512 B | 20,900 B |

## 构建和日常运行

从工程根目录执行。Windows 构建使用 RISC-V GCC 和 Vivado。用 `-BoardFiles` 指定含 `pynq-z2` 子目录的板卡定义目录。现有板卡登录文件也可通过 `-CredentialPath` 指定。板卡连接与工具说明（../../../../02_验证与工具/flow/pynq_z2/README.md）

```powershell
$photo = 'demo/pynq_z2/deer_test26.png'
$wav = (Get-ChildItem '03_实验与结果/results/bench/kws/samples/wavs/yes' -Filter '*.wav' | Select-Object -First 1).FullName
& ./02_验证与工具/tools/run_shared_inference.ps1 -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechTestRoot $speech

$out = 'E:/codexproject/epv32_rebuilt'
& ./02_验证与工具/tools/build_shared_inference.ps1 -OutputDirectory $out -BoardFiles $boards
& ./02_验证与工具/tools/run_shared_inference.ps1 -OverlayDirectory "$out/shared" -InputPath @($photo, $wav, $photo)
```

固定阈值的图像全量对照可用 `02_验证与工具/tools/eval_cifar_flip.py` 的 `--board --shared --firmware adaptive --verify` 及 `--overlay-dir`。10×10 同时指定 `--model-dir 03_实验与结果/results/bench/cifar10x10_20261204 --margin 3`。用 `--firmware single` 复测一次计算，用 `--request-batch` 选择电脑一次发送的请求数。复查 AutoTile 执行 `python -B -m pytest -q 02_验证与工具/tools/autotile/tests`。

用 RISC-V GCC 16.1.0、Vivado 2026.1 和 TUL PYNQ-Z2 A.0 版板卡定义，从工程包源码目录重建。8×8、10×10、关键词三份固件和 FPGA 配置中的编程数据均逐字节一致，29 个 AutoTile 测试通过。RTL 仿真连续提交三次同一图像，分别选择单次、镜像复算、单次，返回三个顺序编号及预期的十类整数分数。图像连续请求仿真（../../../../02_验证与工具/tb/pynq_image_stream.v）

工程的逐层测量参考 Google CFU Playground。语音首层借鉴多输出卷积复用窗口与权重的思路，并针对 EPV32 的八个向量寄存器排列三个输入帧与三个权重向量。Google CFU Playground（https://github.com/google/CFU-Playground） · Arm CMSIS-NN 卷积实现（https://github.com/ARM-software/CMSIS-NN/blob/main/Source/ConvolutionFunctions/arm_nn_mat_mult_kernel_s8_s16.c）
