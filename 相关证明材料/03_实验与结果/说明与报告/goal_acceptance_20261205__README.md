# 跨图源准确率与第二层卷积最终复核

2026 年 12 月 5 日，在 PYNQ-Z2 上完成验证的 RV32IM 端侧神经网络加速芯片原型。本轮没有改变权重、输入预处理或复算规则，只对当前默认固件和混源镜像固件重新执行完整实板验收，并复核源码重建、RTL、指令编码和整数参考。

测试频率为实测 **30.303 MHz**。五来源共 **21,469 张**，按原图顺序连续提交，队列大小 32。

## 准确率

当前默认档仍为原 10×10 同权重均衡档；混源档只改变需要水平镜像时的第二组权重。两版使用相同首遍分数和逐图复算决定。

| 图源 | 张数 | 默认正确 | 混源正确 | 改对 / 改错 | 净变化 | 准确率变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 官方 | 10,000 | 6,140 | 6,166 | 460 / 434 | +26 | +0.26 个百分点 |
| CIFAR-10.1 v6 | 2,000 | 966 | 976 | 104 / 94 | +10 | +0.50 个百分点 |
| CIFAR-10.2 | 2,000 | 984 | 968 | 90 / 106 | −16 | −0.80 个百分点 |
| STL-10 九个共同类别 | 7,200 | 3,609 | 3,726 | 410 / 293 | +117 | +1.625 个百分点 |
| COCO 六类主体裁图 | 269 | 89 | 96 | 16 / 9 | +7 | +2.602 个百分点 |
| **合计** | **21,469** | **11,788** | **11,932** | **1,080 / 936** | **+144** | **+0.671 个百分点** |

默认档在五个来源均保持原正确数。混源档在四个来源提高，但 CIFAR-10.2 少认对 16 张，因此继续作为可选配置，不替换默认权重。这里的 21,469 张是五来源混合微平均，不是独立、均衡的十类测试集：三套 CIFAR 系列占约 65%，STL-10 没有蛙类，COCO 仅含六类且飞机只有 29 张。后续普通补训虽然在新 Open Images 上分别多认对 13 和 25 张，但两套都在 CIFAR-10 官方集和 CIFAR-10.2 上退步，也未采用。配对训练与来源拆解（../image_cross_source_detail_20261205/README.md） · 逐类结果（acceptance_by_class.csv） · 逐来源汇总（acceptance_by_source.csv）

另有一套后续 robustness 可选版权重：CIFAR-10 为 6,235 / 10,000，比默认高 0.95 个百分点；在加入 512 张 Open Images 的六来源 21,981 张上，微平均由 12,003 提高到 12,244，即 +1.10 个百分点。但 CIFAR-10.2 为 961 / 2,000，比默认少 23 张，所以仍只作为可选档。六来源实板结果（../image_robustness_20261205/README.md）

## 第二层卷积的累计收益

以下均为同一份 10×10 权重、同一主频的实板测量。第二层每遍由 **17,165 降到 15,405 周期**，累计少 **1,760 周期（10.25%）**。

| 改动 | 第二层每遍 | 本步节省 |
| --- | ---: | ---: |
| 最初逐行实现 | 17,165 | — |
| 2 列 × 3 行输出块 | 16,385 | 780 |
| 按激活首次使用顺序读取 | 15,789 | 596 |
| 重量化与 ReLU 融合 | 15,645 | 144 |
| 每次处理两组输入通道 | **15,405** | **240** |

2×3 输出块使实际输入读取从 **2,304 减到 1,920 个 32 位字**，乘数读取另少 80 个字；权重读取 3,456 个 32 位字和 5,184 次 `VMAC4S` 保持不变。后续读取顺序、融合指令和通道分组没有增加这些读取或乘加次数。分类输入复用不改变第二层周期，另使池化+分类每遍省 39 周期；2×3 输出块同批整网省 812 周期，其中第二层占 780 周期，池化+分类另有 32 周期变化，不能把 812 全部归因于输出块。指令计数（../image_cross_source_detail_20261205/rtl_instruction_counts.txt） · 生成代码（../../../../02_验证与工具/tools/autotile/codegen.py）

| 固定原权重 | 最初 | 当前 | 每张平均节省 |
| --- | ---: | ---: | ---: |
| CIFAR-10 官方 10,000 张，含镜像 | 54,065.66 | 51,239.14 | **2,826.51（5.23%）** |
| 五来源 21,469 张，含镜像 | 55,260.74 | 52,373.22 | **2,887.52（5.23%）** |
| 10×10 单遍整网 | 34,131 | 32,300 | 1,831 |
| 10×10 双遍整网 | 68,262 | 64,600 | 3,662 |

官方集平均板内时间由约 **1.7842 ms 降到 1.6909 ms**。第 95 百分位由最初 70,436 降到 **66,774 周期**。12×12 夜景档的第二层每遍由 30,949 降到 27,725 周期，累计少 3,224 周期（10.42%）。逐图周期（acceptance_by_source.csv） · 12×12 对照（../image_cross_source_detail_20261205/README.md）

## 为什么换图源容易认错

同一权重、同一张原图的 32×32 与 10×10 对照表明，下采样会明显损失细节：官方测试正确数 7,903→6,714，STL-10 为 4,446→3,775。STL-10 的卡车 494→294、鸟 452→315、狗 273→259。另一组 104 张主体裁图只替换框外背景，78 张改变分类；汽车 14/18、卡车 12/18、猫 13/18、狗 15/18 对背景替换敏感。同权重分辨率对照（../image_conv2_20261205/README.md） · 主体与框外细节（../image_cross_source_detail_20261205/README.md）

新 Open Images 的 384 张实板对照进一步显示，狗从 41/96 降到 5/96，卡车从 44/96 降到 22/96，猫却从 37/96 升到 57/96。也就是说，猫和狗不能靠同一种“更清晰”或“更模糊”规则同时改善；车辆还同时受主体占比、背景和拍摄角度影响。这是后续训练按来源和类别分别选权重的依据。

## 逐图等价与源码重建

- 当前默认档的 21,469 行首遍、镜像、最终十类分数、复算决定和预测，与最初实板归档逐项一致。
- 混源档的相同字段及五段周期，与归档混源结果逐项一致。
- 从当前源码重新构建 `resident.bin`、`image10.bin`、`image.bin`、`kws.bin`、`kws_events.bin`，五份均与随包文件 SHA256 相同。构建日志（prepare_only_build.txt） · 等价检查（comparison_checks.json）
- 默认 10×10 常驻程序 21,548 字节，静态占用 27,644 字节，剩余栈 20,996 字节；12×12 夜景常驻程序 23,212 字节，剩余栈 18,308 字节。

## 处理器与代码检查

| 检查 | 结果 |
| --- | --- |
| AutoTile | 29 / 29 通过 |
| EPV 指令编码三方一致 | 20 / 20 通过 |
| 黄金整数参考自检 | 388 / 388 通过 |
| RTL `epv_selftest` | PASS，fails=0，4,680 周期 |
| 官方 RV32UI | 42 / 42 通过 |
| 官方 RV32UM | 8 / 8 通过 |
| 官方 RV32MI | 16 / 16 通过 |

当前 FPGA 配置字 SHA256 为 `2D072C9079F35914994FB2D2C39CC75EFBD6A0BFBB48A879B07FDE5949409DF1`，10×10、12×12 和融合指令目录中的 `.bit` 相同。布局布线后建立余量 1.949 ns、保持余量 0.045 ns；使用 12,585 LUT、4,078 寄存器、13 个块 RAM、20 个 DSP。时序（../../pynq_z2/image_night_vehicle_fused_30mhz/timing_summary_routed.rpt） · 资源（../../pynq_z2/image_night_vehicle_fused_30mhz/utilization_placed.rpt）

同一连接依次提交鹿图、短 WAV、同一张鹿图：两次图像均为 `deer`、32,732 周期，十类分数相同；短 WAV 判为 `yes`、39,196 周期。混合输入记录（mixed_input_smoke.txt）

另用正式 `official` 连续语音档重放同一份 38 分 49 秒录音。板上 ARM 提取特征，EPV32 完成 9,313 窗的分类和触发；111,756 个分类分数及 9,313 个触发决定与电脑整数参考逐项相同。本次板内总用时 97.696 秒，上传另计 13.840 秒。连续语音复验（continuous_speech_smoke.txt）

## 独立工程包

本阶段最初封装了 2,610 个条目。12 月 5 日晚补入六轮车型实验后，同名《跨源诊断与卷积最终验收版》共 3,056 个文件，227,147,072 字节，已全部解压读取。从解压目录重建的五份正式固件与包内对应文件逐字节相同，再次调用正常入口，鹿图返回 `deer`、32,732 周期。初次解压后实板（unpacked_board_smoke.txt） · 六轮车型工程复核（../image_truck_diverse_20261205/README.md）

## 复跑

在工程根目录运行。`$images` 为本次使用的五来源合并数组；独立解压时用 `-CredentialPath` 指向已有板卡登录文件。构建脚本中的 `-ReuseClassifierInput`、`-FuseConv2RequantRelu`、`-PairConv2Chunks` 默认关闭，复现当前默认性能时必须显式传入。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced `
  -ImageTestPath $images -ImageResults ./current_default_all.csv
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_transfer_30mhz `
  -ImageTestPath $images -ImageResults ./mixed_source_all.csv
python -B 03_实验与结果/results/bench/goal_acceptance_20261205/verify_acceptance.py

python -B -m pytest -q 02_验证与工具/tools/autotile/tests
python -B 02_验证与工具/tools/check_encoding_consistency.py
python -B 02_验证与工具/tb/golden/epv_iss.py
python -B 02_验证与工具/flow/rt.py bench 01_设计源码/sw/bench/epv_selftest.c --max-cyc 400000
python -B 02_验证与工具/flow/rt.py riscv rv32ui
python -B 02_验证与工具/flow/rt.py riscv rv32um
python -B 02_验证与工具/flow/rt.py riscv rv32mi

& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput `
  -FuseConv2RequantRelu -PairConv2Chunks -OutputDirectory E:/codexproject/epv32_rebuild
```
