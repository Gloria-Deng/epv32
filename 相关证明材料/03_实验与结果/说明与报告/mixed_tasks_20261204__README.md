# 《端侧神经网络加速芯片》多档推理工程验收

**PYNQ-Z2 实板通过三档图像、连续关键词识别和交替运行。** 同一份 FPGA 配置包含 RISC-V 计算核、INT8 向量执行单元及 48 KiB 程序存储。ARM 负责输入和更换软件，RISC-V 计算分类分数并决定图像是否需要复算。作品的工程形态是 FPGA 上验证的芯片设计原型。RISC-V 核（../../../../01_设计源码/rtl/epv32_core.v） · 向量执行单元（../../../../01_设计源码/rtl/epv32_epv.v） · 板级顶层（../../../../01_设计源码/rtl/board/epv32_pynq_top.v）

## 实板结果

图像每档各跑 CIFAR-10 官方全部 10,000 张，每张一个请求，核对编号、首遍与最终十类分数、是否复算及预测。语音使用 Speech Commands v0.02 官方全部 4,890 条，核对全部 58,680 个分数和预测。表中板内用时来自本次从源码构建的配置，时钟为 30.30303 MHz。图像统计固件报告的任务周期，语音统计各计算层周期之和。电脑准备输入、传输和等待另计。

| 档位 | 正确数 | 准确率 | 追加一遍 | 板内平均，语音为中位数 | 板内 95% 耗时 |
|---|---:|---:|---:|---:|---:|
| 8×8 快速 | 5,848 / 10,000 | 58.48% | 1,981 张 | 1.107 ms | 1.865 ms |
| 8×8 均衡 | 5,908 / 10,000 | 59.08% | 5,335 张 | 1.424 ms | 1.865 ms |
| 10×10 精度 | 6,072 / 10,000 | 60.72% | 2,245 张 | 2.435 ms | 4.005 ms |
| 关键词识别 | 3,668 / 4,890 | 75.01% | 每条一遍 | 38,814 周期，1.281 ms | 1.281 ms |

快速档逐图数据（image_fast.csv） · 均衡档逐图数据（image_balanced.csv） · 精度档逐图数据（image_high.csv） · 语音全量结果（speech_release.txt）

### 哪一种图像改动值得采用

RISC-V 比较首选类别与次选类别的分差。8×8 快速档在分差不超过 2 时镜像复算，均衡档将阈值调为 8。10×10 沿用阈值 3。均衡档比快速档多算 3,354 次镜像，纠正 205 张、同时改错 145 张，净多认对 60 张，每张平均多用 0.317 ms。两档使用同一份 8×8 权重和程序，连续输入可逐张切换。对一张首遍分差为 5 的鹿图，实板连续返回编号 1 至 5，按快速、均衡、均衡、单次、快速执行，计算次数依次为 1、2、2、1、1。连续切档实测（mode_sequence.csv） · 图像固件（../../../../01_设计源码/sw/bench/board_demo.c）

另一种候选先运行 8×8，只把分差小的图交给 10×10。两种方案在 4,000 张验证图、平均板内预算 1.50 ms 下分别选定规则，再读官方测试图。跨分辨率同样认对 5,908 张，单张较慢路径预计约 2.90 ms，尚需计入换模型的时间。两种方案在同一张图上有时做出不同选择，分别有 540 张只有其中一种答对。本版采用单尺寸镜像。按输入难度决定计算量的公开先例见 BranchyNet。完整实验和复跑命令（../cifar_resolution_cascade_20261204/README.md） · BranchyNet 原始实现（https://github.com/kunglab/branchynet）

### 交替运行图片和语音

固定 FPGA 配置、主频、输入及顺序，预先加载过三份固件，再按六种两两切换的顺序重复 12 次，共 72 次，每种目标固件各 24 次。每次切换后用独立整数计算校对第一条输入。ARM 时间包含打开固件文件、保持核心复位、写入程序以及确认写入完成。电脑时间从请求换模型开始，到收到第一条分类结果为止。图片和语音特征已经准备好，首次连接、传送 FPGA 配置和编译板端写入函数另计。

| 切换目标 | 原版 ARM 中位数 | 本版纯 Python | 本版原生 32 位写入 | 原版电脑收到首个结果 | 本版电脑收到首个结果 |
|---|---:|---:|---:|---:|---:|
| 8×8 图像 | 35.212 ms | 16.273 ms | 5.540 ms | 40.853 ms | 13.393 ms |
| 10×10 图像 | 38.266 ms | 17.488 ms | 5.801 ms | 45.507 ms | 14.662 ms |
| 语音 | 26.265 ms | 12.233 ms | 4.002 ms | 34.153 ms | 12.118 ms |

板端用小段 C 将程序按 32 位依次写入映射地址。正常输入继续使用 32 位写入，保持跨设备提交前后的读取顺序。首次使用时工程尝试用板上的 C 编译器编译，后续连接复用已编译的文件。编译器不可用时会使用 Python 实现。此前的固件也用本版运行入口实际执行了图片、录音、图片三次请求。旧版切换（switch_previous.csv） · 纯 Python 切换（switch_current.csv） · 同一 FPGA 上的原生写入（switch_native.csv） · 新构建配置的切换（switch_release.csv） · 旧固件调用（previous_firmware_current_host.txt） · 写入源码（../../../../02_验证与工具/flow/pynq_z2/epv32_mmio_write.c） · PYNQ 官方内存映射实现（https://github.com/Xilinx/PYNQ/blob/v2.7.0/pynq/mmio.py）

### 语音连续输入

ARM 写入 512 B 特征并提交编号，RISC-V 写回周期和 12 个有符号分数后返回相同编号。处理下一条语音时，核心继续等待新请求。旧语音固件继续使用原有调用方式。官方测试从 WAV 特征提取到逐项核对的总时间，同一 FPGA 下，旧版逐条为 36.083 秒。新程序逐条为 24.911 秒，每次发送 16 条为 18.042 秒。新构建配置每批 16 条为 17.245 秒。批量等待从提交整批开始计时，包含排在前面的输入。交互输入可按单条调用。旧版全量（speech_previous.txt） · 新版逐条（speech_current_1.txt） · 新版每批 16 条（speech_current_16.txt） · 新配置全量（speech_release.txt） · 语音程序（../../../../01_设计源码/sw/kws/kws_bench.c） · 连续和旧式调用的电路仿真（speech_rtl.txt）

## 电路和下一处优化

本次重新完成 Vivado 布线。电路使用 12,684 个 LUT、4,081 个寄存器、13 个块 RAM 单元和 20 个 DSP。建立时间裕量为 1.872 ns，保持时间裕量为 0.039 ns。三份固件均在 48 KiB 存储内运行。资源报告（../../pynq_z2/mixed_30mhz/utilization_placed.rpt） · 布线后时序（../../pynq_z2/mixed_30mhz/timing_summary_routed.rpt）

| 程序 | 文件字节 | 未初始化静态数据 | 输入预留 | 剩余给栈的空间 |
|---|---:|---:|---:|---:|
| 8×8 图像 | 28,496 B | 5,572 B | 512 B | 14,572 B |
| 10×10 图像 | 31,028 B | 9,224 B | 512 B | 8,388 B |
| 语音 | 21,644 B | 6,352 B | 512 B | 20,644 B |

**优先优化 10×10 的第二层卷积。** 实板第一遍的首层卷积为 19,846 周期，第二层为 31,651，池化和分类合计 8,114，均为 10,000 张的中位数。第二层占这三段的 53.1%。若这层减少约五分之一周期，第一遍有望节省约 6,330 周期。实际整网收益还需计入决定复算和数据搬运的时间。逐图、逐段测量（image_high.csv） · 生成卷积的代码（../../../../02_验证与工具/tools/autotile/codegen.py）

准确率方向优先检查两组常混类别。10×10 单次在独立于权重训练的 4,000 张验证图上，狗被认成猫 82 次、猫被认成狗 59 次，汽车被认成卡车 66 次、卡车被认成汽车 59 次。两个训练起点中较好的一个，浮点验证认对 2,436 张，整数认对 2,440 张。仅提高运算精度缺少直接收益。语音最值得投入的是连续识别，已有回放命中 36 / 64 个目标，1,033 秒非目标语音中触发 5 次，折算约 17.42 次/小时，目标触发中位延迟 1,000 ms。下一步分开开发和留出说话人及背景，记录时长与事件数。逐图验证结果（../cifar10x10_20261204/validation.csv） · 两组图像训练结果（../cifar10x10_20261204/summary.csv） · 语音连续回放（../shared_inference_20261204/README.md）

## 从工程包运行

已从单独目录解压工程包并重新编译。三份裸机程序与包内文件逐字节一致，29 项 AutoTile 测试全部通过。从包内默认入口交替执行均衡档图片和 WAV，又对 4,890 条录音逐项核对。关闭原生写入后，12 次往返切换的分类结果也都正确。独立构建（package_build.txt） · 包内交替输入（package_inputs.txt） · 包内完整语音及板内 95% 周期（package_speech.txt） · 纯 Python 复验（package_portable_switch.txt）

在解压的源码目录执行以下命令。连接使用已有 PYNQ-Z2 登录文件。可把现有文件位置传给 `-CredentialPath`。使用电脑上的 Python、NumPy、PyTorch、Pillow、PyArrow、Paramiko 和 Flask。完整数据集由调用者指定。板卡连接与构建依赖（../../../../02_验证与工具/flow/pynq_z2/README.md）

```powershell
$photo = 'demo/pynq_z2/deer_test26.png'
$wav = (Get-ChildItem '03_实验与结果/results/bench/kws/samples/wavs/yes' -Filter '*.wav' | Select-Object -First 1).FullName
& ./02_验证与工具/tools/run_shared_inference.ps1 -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/run_shared_inference.ps1 -Balanced -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechTestRoot $speech -SpeechBatchSize 16
& ./02_验证与工具/tools/build_shared_inference.ps1 -OutputDirectory $out -BoardFiles $boards
```

`$speech` 指 Speech Commands v0.02 官方测试集解压目录，`$out` 是构建输出目录，`$boards` 指包含 `pynq-z2` 的 Vivado 板卡定义目录。以下命令从工程目录读取完整 CIFAR-10 测试文件，生成逐图结果，并在同一块板上测量交替调用。将 `$cifar` 设为测试集文件的完整路径。

```powershell
$key = Import-Clixml -LiteralPath (& ./02_验证与工具/flow/pynq_z2/resolve_board_credential.ps1)
$env:EPV32_DEMO_USER = $key.UserName
$env:EPV32_DEMO_PASSWORD = $key.GetNetworkCredential().Password
try {
    python -B 02_验证与工具/tools/eval_cifar_flip.py $cifar --board --shared --verify --firmware adaptive --output fast.csv
    python -B 02_验证与工具/tools/eval_cifar_flip.py $cifar --board --shared --verify --firmware balanced --output balanced.csv
    python -B 02_验证与工具/tools/eval_cifar_flip.py $cifar --board --shared --verify --firmware adaptive --model-dir 03_实验与结果/results/bench/cifar10x10_20261204 --output high.csv
    python -B 02_验证与工具/tools/measure_shared_switch.py --output switch.csv
} finally {
    Remove-Item Env:EPV32_DEMO_PASSWORD
}
```
