# 12×12 首层 5×3 研发与实板采纳

本目录完成十天任务书的芯片线第 1、2、4、6 天，并保存第 8、9 天集成证据。起点是 2026 年 12 月 6 日验收的 20 VRF 首层四乘四复核版，RTL 和位流始终未改。

## 结论

采纳 **5×3 首层**作为 12×12 默认配置，第二层继续使用正式 4×4，量化、ReLU、RGB 排列和单遍权重不变。

- 23,645 张八来源：12,863 正确，逐图 38 项零差异；整图平均 39,784.58→36,603.58 周期，P95 39,789→36,608，全部图片省 3,181 周期。
- 333 个固定车辆输入：13 正确，逐图 38 项零差异；平均 39,784.32→36,603.32，P95 39,787→36,606。
- 首层板端 16,305→13,124 周期，第二层 19,227 和 pool+FC 3,820 不变。
- 图像固件 36,216→37,096 B，常驻固件 23,056→23,936 B，可用栈 18,468→17,588 B。程序与栈均能放入现有 48 KiB RAM，位流哈希不变。

5×2 已通过同样检查，但 5×3 在同 333 输入上再省 420 周期，因此只采纳 5×3。

## 第 1 天：正式固件与固定输入

从正常入口重建 12×12 到 E:/codexproject/epv32_20vrf_next10/original12。shared 下 image.bin、image10.bin、resident.bin、kws.bin、kws_events.bin 与 03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz 逐字节一致。image10.bin 36,216 B，resident.bin 23,056 B，可用栈 18,468 B。

lead 在 30.303 MHz 复跑 333 个固定输入，13/333，汽车 4/187、卡车 9/146，平均 39,784.32、P95 39,787；38 项和所有周期与独立验收归档逐行相同。正式版 23,645 张也复跑为 12,863 正确、平均 39,784.58、P95 39,789。证据在 day1_firmware_compare.json（day1_firmware_compare.json） 和 next10_delivery（../next10_delivery_20261216/README.md）。

## 第 2 天：2×3 首层时间分解

同一 Icarus 整固件、同一 image12.mem、正式 20 VRF RTL，对 conv1 ELF 区间逐周期分类。指令数与停等分开，每个活跃周期只归一类，周期、指令、停等和标量读写守恒全部成立。

| 项目 | 指令/事件 | 停等周期 | 周期 |
|---|---:|---:|---:|
| RGB 预打包 | 1,312 | 0 | 1,312 |
| 权重 LVB | 720 | 3,599 | 4,319 |
| 偏置与乘数 LVB | 84 | 420 | 504 |
| 标量输入读取 | 1,920 | 1,519 | 3,439 |
| VMAC4S | 3,600 | 0 | 3,600 |
| 写回 | 1,200 | 0 | 1,200 |
| 其它 | 1,264 | 1 | 1,265 |
| 合计 | 10,100 | 5,539 | 15,639 |

权重读取 2,880 个 32 位字，是最大可省项；因此第 6 天选择 5×3，而不是输入复用。仿真 conv1 为 16,304 周期，板端为 16,305，差 1 周期来自固件 epv_rd_cycle 与 ELF 区间计数位置不同。原始结果见 day2_original/profile.json（day2_original/profile.json）。

## 第 4 天：5×2 正确性与整固件 A/B

5×2 使用 v0..v9 十个累加器、v18 权重、v19 乘数，无 spill/SVB。5×2 沿宽度排两列、沿高度排五行，共 10 块，覆盖 10×10 输出。

45 个输入包括 24 张真实照片、12 个道路裁剪、4 个边缘色差和 5 个饱和正负输入。每个输入 1,600 个首层字节，共 72,000 字节，与朴素整数卷积和正式版零差异；450 个最终分数零差异。见 day4_byte_check/byte_check.json（day4_byte_check/byte_check.json）。

| 指标 | 正式 2×3 | 5×2 | 变化 |
|---|---:|---:|---:|
| 仿真 conv1 | 16,304 | 13,543 | −2,761 |
| 仿真整图 | 39,793 | 37,032 | −2,761 |
| 权重 LVB | 720 | 360 | −360 |
| 权重字数 | 2,880 | 1,440 | −1,440 |
| host 输入读取 | 432 | 432 | 0 |
| packed RGB 读取 | 1,488 | 1,284 | −204 |
| 输出写回 | 400 | 400 | 0 |
| 栈写 | 192 | 200 | +8 |
| 图像固件 B | 36,216 | 36,268 | +52 |
| 可用栈 B | 18,468 | 18,412 | −56 |

板端 333 输入 conv1 为 13,544，整图平均 37,023.32、P95 37,026，38 项零差异。

## 第 6 天：唯一对手方案 5×3

5×3 使用 v0..v14 十五个累加器、v18 权重、v19 乘数。主区为两列三行，共六块 5×3。末行用两块 5×1，共 8 块。45 个输入的 72,000 个首层字节和 450 个最终分数同样零差异，见 day6_5x3_byte_check/byte_check.json（day6_5x3_byte_check/byte_check.json）。

| 指标 | 正式 2×3 | 5×2 | 5×3 |
|---|---:|---:|---:|
| 仿真 conv1 | 16,304 | 13,543 | 13,123 |
| 仿真整图 | 39,793 | 37,032 | 36,612 |
| 权重 LVB | 720 | 360 | 288 |
| 权重字数 | 2,880 | 1,440 | 1,152 |
| host 输入读取 | 432 | 432 | 432 |
| packed RGB 读取 | 1,488 | 1,284 | 1,324 |
| 输出写回 | 400 | 400 | 400 |
| 栈写 | 192 | 200 | 220 |
| 图像固件 B | 36,216 | 36,268 | 37,096 |
| 常驻固件 B | 23,056 | 23,108 | 23,936 |
| 可用栈 B | 18,468 | 18,412 | 17,588 |

5×3 比 5×2 多 40 次 packed RGB 读取和 20 次栈写，但再少 72 次权重 LVB，净省 420 周期。5×3 的权重停等 1,439 周期，仍是主要可省时间。证据见 day6_5x3_ab/day6_ab_metrics.json（day6_5x3_ab/day6_ab_metrics.json）。

## 第 8 天：实板采纳

正式版与 5×3 在同一块 PYNQ-Z2、30.303 MHz 下交替运行八张固定输入三轮，两轮各自的 38 项和硬件周期完全重复，每张每次均省 3,181 周期。随后跑完整 23,645 张和 333 个固定车辆输入，结果如结论。逐图比较见 day8_5x3_compare_23645.json（../next10_delivery_20261216/day8_5x3_compare_23645.json） 与 day6_5x3_compare_333.json（../next10_delivery_20261216/day6_5x3_compare_333.json）。

## 第 9 天：默认入口、旧内核与自检

- 12×12 正常构建默认 5×3，与显式 `-Conv1WideTile 5x3` 的五程序逐字节一致。
- 10×10 正常构建仍为 4×4 首层、6×3 第二层，与正式版五程序逐字节一致。
- `-Conv1WideTile off` 恢复旧 2×3 首层，同时保留正式 4×4 第二层，五程序与原正式版逐字节一致。
- AutoTile 40/40 通过。旧 four-cols/four-rows 生成源码哈希保持不变；新 5×2/5×3 覆盖、寄存器、末行和最右列检查通过。
- EPV 普通与 20 寄存器专用自检 fails=0；指令模拟器 7/7 全一致；20 条编码三方一致；rv32ui 42/42、rv32um 8/8、rv32mi 16/16；EPV 开与关两档 RTL lint 均为 0。
- 10×10 21,469 张仍为 11,788 正确、平均 35,245.23、P95 45,052；连续语音 111,756 个分数和 9,313 个触发决定全部一致。
- 333 个人工框视图和 241 个自动视图在采纳固件上十分数与预测全部一致。

## 复现命令

在 01_项目源库_整合版 下运行：

```powershell
$work = 'E:/codexproject/epv32_20vrf_next10'
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -OutputDirectory "$work/adopted12"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -OutputDirectory "$work/legacy12" -Conv1WideTile off
python -B 03_实验与结果/results/bench/conv1_12_vrf20_next/day6_check_conv1_12.py --candidate-src "$work/adopted12/image10/src" --formal-src "$work/legacy12/image10/src" --out 03_实验与结果/results/bench/conv1_12_vrf20_next/recheck_5x3
python -B 03_实验与结果/results/bench/conv1_12_vrf20_next/day6_ab_profile.py --formal "$work/legacy12" --candidate "$work/adopted12" --out 03_实验与结果/results/bench/conv1_12_vrf20_next/recheck_5x3_ab
python -B -m pytest 02_验证与工具/tools/autotile/tests -q -p no:cacheprovider
```

12×12 实板使用 `-OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_conv1_5x3_30mhz`。旧内核使用 `03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz`。
