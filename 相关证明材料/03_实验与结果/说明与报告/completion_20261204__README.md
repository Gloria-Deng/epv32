# 工程复测与选版

本版使用同一份 PYNQ-Z2 FPGA 配置运行四档图像、单条语音和设备端连续语音。10×10 均衡档实板跑完 CIFAR-10 官方测试集，**认对 6,136 / 10,000，平均板内 2.0390 ms**。相对此前 6,111 张、2.0736 ms，改对 60 张、改错 35 张。常驻固件为 20,960 字节，可供栈使用 21,588 字节。

| 四档图像实板结果 | 正确数 | 平均板内用时 | 板内第 95 百分位 | 镜像复算 |
|---|---:|---:|---:|---:|
| 8×8 快速 | 5,848 / 10,000 | 1.1054 ms | 1.8620 ms | 19.81% |
| 8×8 均衡 | 5,908 / 10,000 | 1.4218 ms | 1.8620 ms | 53.35% |
| 10×10 标准 | 6,072 / 10,000 | 1.6937 ms | 2.7937 ms | 22.45% |
| 10×10 均衡 | **6,136 / 10,000** | **2.0390 ms** | 2.7938 ms | 46.79% |

四档都按官方测试图逐张与电脑整数参考核对。8×8 快速（image8_fast.csv） · 8×8 均衡（image8_balanced.csv） · 10×10 标准（image10_standard.csv）

5,321 张 10×10 均衡图算一遍，4,679 张算两遍。镜像分差阈值 8 用 2,048 张训练校准图和固定 4,000 张验证图选出。按实测单遍、双遍周期估算，验证集平均 61,705.2 个周期，认对 2,492 张，阈值 5 得 2,477 张。阈值选择（image_calibration.csv） · 10×10 均衡逐图（image_vmac4s_margin8.csv）

## 同权重的卷积改动

第二层对一行的六个输出位置共用权重。原先每个乘加先用 `MVX` 将通用寄存器里的四个字节广播到向量寄存器，再用 `VMAC4` 累加。新增 `VMAC4S` 直接选择这四个带符号字节，沿用同一组乘法器和四个 32 位累加组。AutoTile 在 10×10 宽卷积生成该指令。24 张内置图每一层均匹配软件整数参考，第二层从 23,830 降至 18,646 周期，第一层 19,847 周期、池化与分类 2,638 周期均相同。固定阈值 5，完整一万张的类别、分数和复算选择逐张相同，平均用时从 **2.0736 ms 降到 1.8458 ms**。同阈值逐图结果（image_vmac4s_margin5.csv） · 原逐层结果（image_layers_old.csv） · 优化后逐层结果（image_layers_vmac4s.csv）

| 30.303 MHz FPGA 布线后 | 前版 | 本版 |
|---|---:|---:|
| LUT | 12,684 | 12,859 |
| 寄存器 | 4,081 | 4,079 |
| 块 RAM | 13 | 13 |
| DSP | 20 | 20 |
| 建立余量 | 1.872 ns | 1.961 ns |
| 保持余量 | 0.039 ns | 0.046 ns |

指令编码由 RTL、汇编产物和指令参考对照，19 条一致。参考执行器测试 386 项通过，AutoTile 测试 29 项通过。指令编码（../../../../01_设计源码/rtl/epv32_defs.vh） · 生成器（../../../../02_验证与工具/tools/autotile/codegen.py） · 当前布线时序（../../pynq_z2/resident_30mhz/timing_summary_routed.rpt）

从解包源码重新编译 Verilator 仿真器，官方 **66 个 RISC-V 程序全部通过**，其中 RV32UI 42 项、RV32UM 8 项、RV32MI 16 项。仿真复测（riscv_tests.txt）

在 MSYS2 中运行 `bash 02_验证与工具/flow/build_sim.sh` 构建仿真器。随后在工程目录分别运行 `python 02_验证与工具/flow/rt.py riscv rv32ui`、`python 02_验证与工具/flow/rt.py riscv rv32um` 和 `python 02_验证与工具/flow/rt.py riscv rv32mi`。编码对照可运行 `python 02_验证与工具/tools/check_encoding_consistency.py`。

两起点都试了中心 2×2 均值。冻结卷积时，两组均低于对应原模型。在联合微调中，相对配对的四区对照，中心均值在第一组少 2 张、第二组多 28 张。两组的进步方向不一致，交付采用原四区权重并使用省下的计算量做额外镜像复算。冻结头对照（image_region_validation.csv） · 两个起点的联合微调（image_warm_summary.csv）

## 连续语音与图音交替

在两种麦克风的独立自然会话上，每种麦克风约 2.497 小时无目标时段。已比较原常驻模型、现用连续模型、仅调触发条件、用原频带加入真实会话训练，以及标准 20–4,000 Hz Mel 加入真实会话训练。多种候选减少了误触发，独立会话的命中没有超过现用模型，交付采用现用连续语音设置。标准 Mel 候选已走一次上传 WAV、ARM 提特征、RISC-V 分类和触发的入口。自然会话摘录 117 窗的 1,404 分数逐窗核对，并用含命中的片段复核了真实触发。自然会话结果、训练与运行（../conversation_20261204/README.md）

最终 FPGA 配置上的普通单条语音复测为 3,668 / 4,890，58,680 个分类分数一致。同一连接的鹿图、单条 `yes`、鹿图依次返回预期类别。2,329.181 秒连续 WAV 上传一次，上传用时 9.73 秒，板端处理 126.12 秒，其中 ARM 特征计算 92.72 秒。9,313 个窗口的 111,756 个分类分数和全部触发决定均复现。目标词命中 68 / 192，其中混噪命中 28 / 96；无目标段误触发 6 次，含目标词区段额外触发 0 次。最终连续语音逐窗输出（final_speech_events.txt） · 语音统计（final_speech_metrics.json） · 整数逐项核对（final_speech_checked.json）

同一组 256 张图固定镜像阈值 5，以单张和每批 32 张分别测量。四次的分类结果、复算决定和分数相同。单张提交的电脑请求中位数从 5.250 ms 到 5.161 ms，第 95 百分位从 7.004 ms 到 7.388 ms。每批 32 张的吞吐从 221.49 提高到 248.31 张/秒，计时包含电脑端准备和参考对照。单张前版（image_io_old_single.csv） · 单张本版（image_io_new_single.csv） · 批量前版（image_io_old_batch.csv） · 批量本版（image_io_new_batch.csv）

同样的图像和音频顺序下，单次请求入口各测 72 次切换。文件到结果中位数由 4.812 ms 变为 4.783 ms，第 95 百分位由 6.538 ms 变为 6.528 ms。ARM 换程序、电脑预处理和核内周期均单独记录。图像的核内加速在这个短输入交替样本中对电脑端等待的影响较小。前版逐次数据（mixed_before.csv） · 本版逐次数据（mixed_after.csv）

## 功耗估算与本地测量准备

Vivado 2026.1 以 25°C 和默认活动估算本版片上总功耗为 1.430 W，其中动态部分 1.291 W。相同设置下，前代独立重建的布线文件估算为 1.457 W，其中动态部分 1.317 W。旧发布包的位流缺少与之匹配的布线文件，前代重建只作配置间参考。两份估算的置信度均为 Medium，复位活动假设可能影响结果。前代重建报告（power_old.rpt） · 本版报告（power_vmac4s.rpt） · AMD 活动估计方法（https://docs.amd.com/r/en-US/ug907-vivado-power-analysis-optimization/Supported-Inputs）

本地采集时，近讲与桌面麦克风分别保留设备名、距离、房间和说话人。先按说话人划分训练、开发、最终评测，再录音。开发与最终评测各安排独立的含目标词会话和无目标会话。给无目标评测预留至少两小时，同一场用两支麦克风同时录下时，时长只按一场计算。输入文件通过 `-SpeechReplay -SpeechEvents -OnDevice -VerifyDevice` 复验。当前 33 个朗读词的待核听片段和时间表已整理到本机 `E:/codexproject/epv32_completion_20261204/reading_review`。下载朗读原始数据后可在其他目录重建。

```powershell
python -B 02_验证与工具/tools/kws_read_speech.py review-audio --parquet ./test-clean.parquet `
  --words 03_实验与结果/results/bench/kws_read_speech_20261204/yes_word_alignment.csv --out ./reading_review
```

整板功耗实测用适配现有供电方式的功率仪。保持主频、程序、同一批输入和采样条件，单独记录空闲功耗、连续推理功耗、完成输入数及测量时长。用连续与空闲的功率之差乘持续时间再除以完成输入数，得到每项增量能耗。完整开发计划仍保留原始赛程。

## 构建与复查

```powershell
& ./02_验证与工具/tools/build_shared_inference.ps1 -OutputDirectory 'E:/codexproject/epv32_final' -Jobs 4
```

在独立目录解包后，使用 Vivado 2026.1 和 GCC 16.1.0 从源码重新构建。生成的五份固件与包内逐字节相同，FPGA 位流去掉生成信息后的 4,045,516 字节配置数据完全相同。加载新构建的配置，普通入口依次识别鹿图、单条 `yes` 和鹿图。设备端 8 秒 WAV 得到 29 窗、348 个分类分数和 2 次触发，逐窗与电脑复算一致。独立重建文件对照（independent_rebuild_checked.txt） · 重建配置的实板连续录音（independent_rebuild_board.txt）

工程解包到另一台机器时，用 `-BoardFiles` 指向 PYNQ-Z2 的板卡定义。选择 10×10 均衡档用 `-HighResolution -Balanced`，单条语音用 `-InputPath`，连续语音用 `-SpeechReplay -SpeechEvents -OnDevice`。运行入口（../../../../02_验证与工具/tools/run_shared_inference.ps1） · 工程打包入口（../../../02_验证与工具/tools/package_resident_project.py） · 赛题与交付材料（../../../../../赛题要求/赛题全文.md）
