# 第二层卷积四路加宽与向量寄存器扩容（2026-12-06）

第 8 天的交付：实现第 7 天指出的唯一可行方向——把向量寄存器从 8 个扩到 16 个，并生成 4×3 十二累加器的新型第二层卷积内核。所有改动落在 RTL、黄金 ISS、AutoTile 与构建脚本；旧固件逐位兼容（v0..v7 编码不变）。

## 仿真实测（Icarus 13，加宽后 RTL，同输入同权重）

| 固件 | conv1 周期 | conv2 周期 | pool+fc | 整图 | 权重 LVB | 权重字 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10×10 现用（3×2 tile） | 14,319 | 15,438 | 2,600 | 32,770 | 864 | 3,456 |
| 10×10 新（4×3 tile） | 14,319 | **11,887** | 2,600 | 29,219 | **432** | 1,728 |
| 12×12 现用 | 16,304 | 27,733 | 3,847 | 48,297 | 1,584 | 6,336 |
| 12×12 新 | 16,304 | **21,723** | 3,847 | 42,287 | **864** | 3,456 |

- 第二层每遍 **−3,551 周期（−23.0%）**，12×12 **−6,010 周期（−21.7%）**；整图（单遍、含镜像流）分别 **−10.8% / −12.4%**。10×10 权重 LVB 从 864 降到 432，与第 7 天模型（3 tiles × 144）一致；12×12 从 1,584 降到 864。
- **整数输出逐项一致**：两尺寸的 14 个结果字中全部十个类分数（首遍 int8 与最终 int16）、镜像/边界字逐项相同，差异只在周期计数（`SCORE_WORDS_IDENTICAL: True`）。逐字节独立校验：两代内核对同一 8×8×16 探针输入的 576 输出与 `02_验证与工具/tools/autotile/reference.py` 逐字节一致（新旧各 0 mismatch）。
- 新固件体积：10×10 31,648 → 32,532 B（+884），12×12 36,356 → 36,892 B（+536）。

## 改动清单

- `01_设计源码/rtl/epv32_defs.vh`：`EPV_VRF_WORDS` 8 → 16。
- `01_设计源码/rtl/epv32_epv.v`：`vd_n/vs1_n/vs2_n/mv_n` 从 [2:0] 改采样 [3:0]；`field_bad` 简化为 bit4 判位（v0..v15 合法）；`o_vd` 4 位。
- `01_设计源码/rtl/epv32_core.v`、`01_设计源码/rtl/epv32_soc.v`、`02_验证与工具/tb/epv32_trace_top.v`：`o_epv_vd` 端口 3 → 4 位。
- `02_验证与工具/tb/golden/epv_iss.py`：VRF 16、字段掩码 & 15、合法边界 <16，自检用例改为 15 合法/16 非法。
- `01_设计源码/sw/inc/epv32_hw.h`：intrinsics 约定 v0..v15（编码不变，寄存器号本就占 5 位字段低 4 位）。
- `02_验证与工具/tools/autotile/codegen.py`：`VRF_WORDS=16`；新增 `four-rows` tile（宽 3 × 高 4 = 12 累加器，权重/乘数钉在 v14/v15）；宽 tile 时不再沿用 v6/v7 旧钉。
- `02_验证与工具/tools/autotile/regalloc.py`：分配上限跟随调用方（codegen 传 16）。
- `02_验证与工具/flow/pynq_z2/build.py`、`02_验证与工具/tools/build_shared_inference.ps1`：`--wide-conv2-tile four-rows` 选项。

## 过程中抓到并修掉的一个真 bug

宽 tile 首版把权重/乘数寄存器交给分配器自由分配：分配器在**空间 tile 循环体内**插入乘数溢出（`epv_svb v0 → at_spill`），第二次 tile 迭代会用累加器残值覆盖溢出槽，乘数回载后全错——第二个 x-tile 起逐位错误（162/576 mismatch）。修法是把权重/乘数钉在 v14/v15（12 累加器 + 2 = 14 ≤ 16，无任何溢出）。教训已写进 codegen 注释：**线性扫描分配器的溢出/回载不能用在循环体内**，宽内核一律钉长寿命寄存器。

## 回归（全部在加宽后 RTL/工具上重跑）

| 检查 | 结果 |
| --- | --- |
| AutoTile 生成器回归 | 29/29 |
| 编码一致性（RTL/头文件/ISS 三方） | 20 条全部一致 |
| 黄金 ISS 自检 | 391/391 |
| RISC-V 指令测试 rv32ui / rv32um / rv32mi | 42 + 8 + 16 = **66/66** |
| EPV RTL 自检固件（`rt.py bench epv_selftest.c`） | PASS，fails=0 |
| conv2 内核逐字节校验（新旧两代 × 576 输出） | 0 mismatch |
| 10×10 / 12×12 整固件 A/B 分数字 | 逐项一致 |

## 复现

在项目目录中运行以下命令。新旧固件分别使用各自的目录。10×10 旧程序随第 7 天权重访存实验提供，可直接用于对照。12×12 的两次构建选同一套权重。仿真输入、Verilog 测试程序随包提供。仿真命令需要 Icarus Verilog 和 RISC-V 工具链。

```powershell
& E:/msys64/usr/bin/bash.exe 02_验证与工具/flow/build_sim.sh
python -B 02_验证与工具/flow/rt.py riscv rv32ui
python -B 02_验证与工具/flow/rt.py riscv rv32um
python -B 02_验证与工具/flow/rt.py riscv rv32mi
python -B 02_验证与工具/flow/rt.py bench 01_设计源码/sw/bench/epv_selftest.c
$ab = '03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab'
$build = 'E:/codexproject/epv32_kernel_comparison'
$vehicle = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory "$build/new10"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle $vehicle -ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks -OutputDirectory "$build/old12"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle $vehicle -OutputDirectory "$build/new12"
python -B "$ab/run_ab.py" --new-src "$build/new10/image10/src" --out "$build/sim10"
python -B "$ab/run_ab12.py" --previous-src "$build/old12/image10/src" --new-src "$build/new12/image10/src" --out "$build/sim12"
```

## 实板结果

正式 10×10 均衡档在五来源 21,469 张上认对 11,788，平均 46,844.19 周期，P95 为 59,762。12×12 单遍在 23,645 张上认对 12,863，平均 42,274.58 周期，P95 为 42,279。另外用已知车辆裁剪补跑 333 次。三个分组均在 38 项逐图对照中得到零差异。官方测试集 6,140/10,000。重测汇总（recheck_counts.csv） · 逐来源结果（board_batch_by_source.csv） · 通用逐图对照程序（ab/day8_batch_compare.py）

原布局布线报告给出 13,314 LUT、5,110 寄存器、13 BRAM、20 DSP，建立余量 +1.118 ns。两份新配置已采用。普通命令使用的位流和配套权重、两组重建命令与采用决定见第 10 天。资源（../../pynq_z2/image10_wide_vrf_30mhz/utilization_placed.rpt） · 时序（../../pynq_z2/image10_wide_vrf_30mhz/timing_summary_routed.rpt） · 正式使用与重建（DAY10_DECISIONS.md）
