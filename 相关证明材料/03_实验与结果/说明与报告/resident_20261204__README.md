# 端侧神经网络加速芯片 · 图像与语音常驻工程

在 PYNQ-Z2 上，同一颗 30.303 MHz 的 EPV32 RISC-V 核用一份 21,032 字节的程序运行两种图像尺寸与一套关键词模型。电脑可以顺序提交图片和录音。任务改变时，计算核继续运行。最高准确率档在 CIFAR-10 官方测试集认对 **6,111 / 10,000 张**，平均板内计算 **2.0736 ms**。上一版为 6,072 张、2.1191 ms。常驻程序（../../../../01_设计源码/sw/bench/resident_inference.c） · 上一版逐图结果（../cifar10_conv2_20261204/README.md）

在同一颗核上另做了单遍计算对照。24 张内置的 10×10 图片使用相同权重，标量 C、手写扩展指令、AutoTile 生成代码的中位周期分别为 **2,932,372.5、294,615、46,315**，输出逐项一致。逐张计算标量 C 耗时与 AutoTile 耗时之比，中位数为 **63.31 倍**，范围为 63.21–63.39 倍。该数包含扩展指令、数据布局和卷积实现的共同收益，计算范围为单遍模型本身。24 张同核同频逐图对照（scalar_vs_autotile.csv） · 测量摘要（scalar_vs_autotile.txt）

## 当前可用的四档图像推理

| 图片入口选项 | 正确数 / 10,000 | 需镜像再算的张数 | 平均板内用时 | 板内第 95 百分位 |
|---|---:|---:|---:|---:|
| 默认，8×8 快速 | 5,848 | 1,981 | 1.1054 ms | 1.8620 ms |
| `-Balanced`，8×8 均衡 | 5,908 | 5,335 | 1.4218 ms | 1.8620 ms |
| `-HighResolution`，10×10 标准 | 6,072 | 2,245 | 1.9032 ms | 3.1359 ms |
| `-HighResolution -Balanced`，10×10 均衡 | 6,111 | 3,317 | 2.0736 ms | 3.1359 ms |

每档各跑完整的 10,000 张，逐图核对首遍、镜像选择和最终分类分数。各档使用同一批官方图片。板内周期按实测主频换算。电脑传输、图片处理及排队另计。8×8 快速（image_fast.csv） · 8×8 均衡（image_balanced.csv） · 10×10 标准（image_high.csv） · 10×10 均衡（image_high_budget.csv）

10×10 每个池化区含 3×3 个位置，现在将四个通道并行累加，并按原规则取整。同权重、同阈值的独立程序中，池化与分类每遍由 8,114 降为 2,637 周期，少 67.5%。整网平均由 2.1191 降为 1.8978 ms，仍认对 6,072 张。24 张内置图共 3,072 个池化结果逐项一致。最终常驻程序重新编译后，首层、第二层、池化与分类的每遍中位数分别为 19,848、23,953、2,628 周期。池化实现（../../../../01_设计源码/sw/bench/board_demo.c） · 独立程序逐图结果（pool10.csv） · 池化值核对（pool_features.txt） · 四种实现逐层对照（pool_builtin.txt）

板上按首遍前两类的分差决定是否镜像复算，把节省的时间分给难图。我们在原有 2.1191 ms 平均预算下，用 2,048 张训练侧图片的分差选择统一阈值 5，这一步只读图片。阈值 5 比阈值 3 多算 1,072 张，官方测试中改对 97 张、改错 58 张。4,000 张独立于训练的固定验证图只多认对 1 张。另一候选按首选类别分别定阈值，官方测试反而少认对 28 张，发布程序采用统一阈值。最高档的官方错分中，狗判为猫有 202 张、猫判为狗有 194 张，为下次改变图像表示提供检查对象。预算与配对比较（../cifar_mirror_budget_20261204/README.md） · 按类别定阈值实验（../cifar_class_margin_20261204/README.md） · 最高档实板逐图数据（image_high_budget.csv）

## 混合输入的实际等待

同一块板、同一台电脑、相同文件和切换顺序。每种方案让 8×8 图像、10×10 图像和语音之间的六种有向切换各发生 12 次，共 72 次。每个结果都核对类别及各类分数。下表从进程内开始处理文件计到电脑收到结果，含读文件和预处理。首次连接和初始化另计。最后一列为 ARM 端切换中位数。

| 运行方式 | 72 次切换中重写程序 | 文件到结果中位数 | 文件到结果第 95 百分位 | ARM 切换 |
|---|---:|---:|---:|---:|
| 三份独立程序，选模型、分类分别请求 | 72 | 11.269 ms | 16.002 ms | 5.135 ms |
| 一份常驻程序，选模型、分类分别请求 | 0 | 6.761 ms | 11.517 ms | 0.105 ms |
| 一份常驻程序，文件和模型一次提交 | 0 | **6.267 ms** | **8.167 ms** | **0.103 ms** |

当前普通入口采用最后一种方式。首次选模型写一次程序，随后 72 次分类的核内请求编号从 1 连续到 72。相比独立程序，文件到结果的中位数少 5.002 ms。72 项反映这组小文件及当前连接的等待时间。内置样本和逐层比较仍可调用独立程序，做完再提交音频或图片会恢复常驻计算。独立程序（independent_mixed.csv） · 常驻，两次请求（resident_two.csv） · 常驻，一次请求（resident_one.csv） · 包内普通入口（package_inputs.txt） · 诊断后继续推理（package_diagnostics.txt）

## 语音识别

Speech Commands v0.02 官方单条测试认对 **3,668 / 4,890（75.01%）**，58,680 个分类分数与软件整数参考一致。常驻程序每条的中位数及第 95 百分位均为 39,196 周期，即 1.2935 ms。独立程序原为 38,814 周期，常驻共用代码每条多 382 周期。单条语音实板输出（kws_all.txt） · 上一版单条结果（../mixed_tasks_20261204/README.md）

独立说话人的 **2,329.181 秒拼接录音**经过正常长录音入口。按 1 秒取窗，每 250 ms 推理一次。9,313 个窗口返回的 111,756 个分数与整数参考全部一致。192 次 `yes` 只检出 **55 次（28.65%）**。1,968.694 秒无目标词时段出现 **20 次误触发**，折合 36.57 次/小时。命中事件从估计发音开始到触发的中位数为 402 ms，第 95 百分位为 968 ms。整段录音由公开短录音和背景声合成。实板计分（continuous_metrics.json） · 逐窗实板输出（continuous_board.txt） · 事件标注（continuous_manifest.json）

192 次目标词中有 76 次在可计分的所有窗口里都没排第一，128 次始终未达到现行触发条件。单独取消防止重复触发的间隔，最多多找回 9 次。保留现行触发设置，下一步训练时让词出现在窗口开头、中间和末尾，用其他说话人及独立背景检验漏词与误触发。分组结果、音频重建与运行命令（../speech_events_20261204/README.md）

## 资源与重建

| 项目 | 结果 |
|---|---:|
| RISC-V 核侧存储 | 49,152 字节 |
| 常驻程序文件 | 21,032 字节 |
| 链接后静态占用，含清零区与对齐 | 27,124 字节 |
| 主机输入区 / 可供栈使用 | 512 / 21,516 字节 |
| FPGA 资源 | 12,684 LUT、4,081 寄存器、13 个块 RAM 单元、20 个 DSP |
| 布线后建立 / 保持时间余量 | +1.872 / +0.039 ns |

使用 Vivado 重新完成综合和布线。新 FPGA 配置剔除文件头后与全量分类时所用的配置数据逐字节相同，重新生成的配置也已用包内混合入口上板。独立解压后从源码生成的常驻、8×8、10×10、语音四份程序与包内文件逐字节相同。可用栈是链接后的空间，真实最大栈深仍取决于运行路径。内存分配（resident_memory.txt） · 解压后重新构建（package_build.txt） · 布线时序（../../pynq_z2/resident_30mhz/timing_summary_routed.rpt） · 资源占用（../../pynq_z2/resident_30mhz/utilization_placed.rpt）

从解压目录再次用重新布线的 FPGA 配置跑完最高档一万张图，准确率、平均周期和第 95 百分位均复现。包内重新测量 24 张图的三种实现，再次得到同核单遍中位加速 63.314 倍。AutoTile 的 29 项现有用例全部通过，从包内 RTL 重建仿真器后，24 张图像和 3 组语音输入的结果逐项一致。再次运行的一万张图（package_high.txt） · 重复测量的三种实现（package_kernel_repeat.txt） · 29 项用例（autotile_tests.txt） · RTL 仿真（autotile_sim.txt）

## 从工程目录运行

本页保存原常驻工程的实测。当前入口的 10×10 均衡档另有新指令与阈值的完整复测。当前工程复测（../completion_20261204/README.md）

本次构建使用 Windows、RISC-V GCC 16.1.0、Vivado 2026.1。电脑推理环境为 Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.14.0、Pillow 12.2.0、PyArrow 26.0.0、Paramiko 5.1.0。下面的命令均从工程包根目录执行。已有登录文件位于工程外时，给推理脚本加 `-CredentialPath` 并传入该文件的绝对路径。

```powershell
$photo = 'demo/pynq_z2/deer_test26.png'
$wav = (Get-ChildItem '03_实验与结果/results/bench/kws/samples/wavs/yes' -Filter '*.wav' | Select-Object -First 1).FullName
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath @($photo, $wav, $photo)
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory 'E:/codexproject/epv32_build'
```

完整 FPGA 构建去掉 `-PrepareOnly`，如本机未安装 PYNQ-Z2 的 Vivado 板卡定义，用 `-BoardFiles` 指定已有目录。已有官方单条语音测试集的用户可用 `-SpeechTestRoot`。连续录音使用 `-SpeechReplay`，加 `-SpeechEvents` 可实测混噪改进版。复核本页常驻程序的事件计分可直接运行下面的命令。构建入口（../../../../02_验证与工具/tools/build_shared_inference.ps1） · 语音复现步骤（../speech_events_20261204/README.md） · 混噪改进逐词对比（../speech_noise_20261204/README.md）

```powershell
$results = '03_实验与结果/results/bench/resident_20261204'
python -B 02_验证与工具/tools/kws_stream_eval.py score --manifest "$results/continuous_manifest.json" --capture "$results/continuous_board.txt" --out 'continuous_metrics_local.json'
```

官方图像全量复测从接收 CIFAR-10 测试 Parquet 文件的入口运行。已按现有项目设置板卡连接环境时，下例逐图对照最高档；把 `$test` 设为自己的测试数据文件路径。

```powershell
python -B 02_验证与工具/tools/eval_cifar_flip.py $test --shared --board --verify --firmware balanced --model-dir 03_实验与结果/results/bench/cifar10x10_20261204 --output image_high_budget_local.csv
python -B 02_验证与工具/tools/measure_image_kernels.py --size 10 --output scalar_vs_autotile_local.csv
```

公开实现中，Arm CMSIS-NN 提供 INT8 均值池化，TensorFlow Speech Commands 提供连续输出的触发处理。两者分别可用于核对整数取整与触发计分的做法。本页的性能、资源与分类结果均取自本工程。Arm 均值池化（https://github.com/ARM-software/CMSIS-NN/blob/main/Source/PoolingFunctions/arm_avgpool_s8.c） · TensorFlow 连续识别（https://github.com/tensorflow/tensorflow/blob/master/tensorflow/examples/speech_commands/recognize_commands.py）
