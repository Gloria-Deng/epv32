# 10×10 首层卷积 4×3 内核（2026-12-06，已采纳）

## 结论

`conv1_wide_tile=(4,3)` 把首层从 **4×2、8 个累加器** 改为 **4×3、12 个累加器**，权重/乘器钉在 v14/v15，合计 14/16 个向量寄存器，无溢出。实板批量验证通过后，已接入正式构建流程并成为 10×10 默认内核；12×12 不受影响。

同一 10×10 实图、同一权重、同一加宽 RTL 的 Icarus A/B：

| 项目 | 复核版 | 4×3 候选 | 变化 |
| --- | ---: | ---: | ---: |
| conv1 周期 | 14,319 | **8,747** | **−5,572（−38.92%）** |
| conv2 周期 | 11,887 | 11,887 | 0 |
| pool+FC 周期 | 2,600 | 2,600 | 0 |
| 首遍整图周期 | 29,219 | **23,647** | **−5,572（−19.07%）** |
| 固件字节 | 32,532 | 33,940 | +1,408（+4.33%） |

首遍十个 int8 分数、最终十个 int16 分数、镜像决定和边界字逐项相同；A/B 框架报告 `Scores and mirror decision equal: True`。conv2 计数保持 `weight_words=1728 weight_events=432`，证明只换了 conv1。

## PYNQ-Z2 实板验收

正式常驻入口在 30.303 MHz 下重跑 21,469 张五来源图片，每次核对 38 项，逐图零差异，正确数仍为 11,788。

| 项目 | 首层采纳前 | 首层采纳后 | 变化 |
| --- | ---: | ---: | ---: |
| conv1 每遍周期 | 14,322 | **8,748** | **−5,574（−38.92%）** |
| conv2 每遍周期 | 11,863 | 11,863 | 0 |
| pool+FC 周期 | 2,609 | 2,609 | 0 |
| 整图平均周期 | 46,844.19 | **38,053.90** | **−8,790.30（−18.76%）** |
| 整图 P95 周期 | 59,762 | **48,614** | **−11,148（−18.65%）** |
| 单遍平均周期 | 29,228.10 | **23,654.10** | −19.07% |
| 两遍平均周期 | 59,757.64 | **48,609.64** | −18.66% |
| 图像固件 | 32,532 B | 33,940 B | +1,408 B |
| 常驻固件 | 22,428 B | 23,832 B | +1,404 B |

独立非常驻候选也跑了同一批 21,469 张，38 项零差异，平均 38,042.86 周期、P95 48,600；正式常驻入口平均 38,053.90 周期、P95 48,614。两者差异来自常驻程序的取指与布局，正式入口以后者为准。逐图结果（board_batch_resident_candidate.csv） · 38 项对照（board_batch_resident_compare.json） · 周期汇总（board_resident_cycle_summary.json）

**采纳决定**：同分数、同镜像决定、所有图片整图周期均下降，且 conv2 与 pool+FC 周期不变，满足“不得以准确率换性能”的条件。正式 `-HighResolution -Balanced` 命令已切换到 `03_实验与结果/results/pynq_z2/image10_conv1_wide_30mhz`。

## 热点与确切计数

复核版 conv1 的输出是 8×8×16（输入 10×10 的 RGB，3×3 VALID）。两种内核的乘加数均为 **2,304 次 VMAC4S**，重量化/ReLU/XMV 均为 **64 次**；差别完全来自空间分块和访存/循环开销。

| conv1 动态计数 | 4×2 复核版 | 4×3 候选 | 变化 |
| --- | ---: | ---: | ---: |
| 权重 LVB | 576 | 216 | −360（−62.5%） |
| 权重读取 32 位字 | 2,304 | 864 | −1,440（−62.5%） |
| 偏置 LVB | 16 | 12 | −4 |
| 乘器 LVB | 8 | 4 | −4 |
| 全部 LVB | 600 | 232 | −368（−61.3%） |
| 全部 EPV 读取字 | 2,400 | 928 | −1,472（−61.3%） |
| VMAC4S | 2,304 | 2,304 | 0 |
| VREQ4 / VRELU8 / XMV | 各 64 | 各 64 | 0 |

复核版有 4 个 y-strip × 2 个 x-tile × 4 个 oc-group × 9 tap = 576 次权重 LVB；候选有 3 个 y-strip（3+3+2 行）× 2 × 4 × 9 = 216 次。尾部 2 行仍使用同一套 12 个累加器寄存器，实际只写 8 个输出，未改变 valid/tail 语义。

计数来源：权重 LVB/读取字由 Icarus 在 conv1 ELF 符号范围内运行时测得（`weight_words` 是实际 EPV 读取字，`weight_lvb_issues` 是提交的权重 LVB 指令）；偏置、乘器、VMAC4S、VREQ4、ReLU、XMV 由生成 C 的固定循环边界精确计数（所有输入走同一路径）。原始行见 `evidence/conv1_counts.txt`。

## 正确性证据

1. **生成路径**：用当前生成器、相同 graph/plan/参数（不传 `conv1_wide_tile`）重新生成的 C，与复核版 `E:/codexproject/epv32_day10_rebuild/image10/src/autotile_cifar10_int8.c` 逐字节相同；正式构建的 `auto` 现在会为 compact 10×10 选择 4×3。
2. **独立逐字节参考**：63 个探针（24 个模型样本、32 个固定种子随机样本、全 −128/−1/0/1/127、两种交替极值）共 **64,512 个 conv1 输出字节，0 mismatch**。期望由独立的朴素 Python `(oy,ox,oc,ky,kx,ic)` 逻辑卷积计算；候选 C 在原生 GCC 的逐字节 EPV 指令模型上执行。该模型不调用生成器的调度，也不使用生成代码计算期望。见 `evidence/byte_check.json`。
3. **RTL 整固件 A/B**：同一 `image10.mem`、同一 Icarus RTL，分数/镜像决定逐项相同，conv1 14,319→8,747，conv2 与 pool+FC 不变。
4. **实板逐图验收**：正式常驻入口 21,469 张、38 项零差异；正确数、镜像次数和三组分数均与采纳前相同，平均周期 −18.76%，P95 −18.65%。

候选的整数操作序列与复核版相同（每输出 9 tap、每 tap 一个 4 通道 VMAC4S，偏置初始化后累加，再相同 VREQ4/ReLU），只是改变空间分块；上述探针覆盖正负数和饱和路径。未改模型、阈值、取景、后处理或评分逻辑。

## 改动范围

- `02_验证与工具/tools/autotile/codegen.py`：新增可选 `conv1_wide_tile` 参数，严格限定 compact 10×10→8×8 RGB CIFAR conv1；复用 `emit_wide_tiles`，在 `selections` 中标记 `wide_rgb-4x3-opt-in`。
- `02_验证与工具/flow/pynq_z2/build.py`、`02_验证与工具/tools/build_shared_inference.ps1`：新增 `--conv1-wide-tile auto|off|4x3`；`auto` 对 compact 10×10 启用 4×3，对 8×8/12×12 保持原路径。
- `02_验证与工具/tools/run_shared_inference.py`：正式 10×10 默认位流目录切换到 `image10_conv1_wide_30mhz`。
- `02_验证与工具/tools/autotile/tests/test_autotile.py`：新增可选内核回归，验证 v0..v11 累加器、v14/v15 长寿命钉寄存器、0 spill/reload，并拒绝 4×4 和非 compact 形状。
- 本目录：生成/编译驱动、独立字节校验、Icarus conv1 计数 A/B、README 与证据。

未修改 RTL 或位流；`02_验证与工具/tools/cifar_pixels.py`、`02_验证与工具/tools/run_shared_inference.py` 的取图逻辑、模型、阈值和后处理均未改变。12×12 的生成结果与采纳前逐字节相同。

## 复现

需要 Python、pytest、RISC-V GCC、Icarus Verilog/vvp 和原生 GCC。正式构建已通过 `auto` 启用首层 4×3；下面的独立候选脚本保留用于 A/B 复现。

```powershell
python -B -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory E:/codexproject/conv1_adopted_rebuild
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced `
  -ImageTestPath E:/codexproject/epv32_image_20261205/all_test_sets.npz `
  -ImageResults E:/codexproject/conv1_adopted_board.csv
python -B 03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/day8_batch_compare.py `
  --reference 03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/board_batch_default.csv `
  --candidate E:/codexproject/conv1_adopted_board.csv `
  --out E:/codexproject/conv1_adopted_compare.json
python -B 03_实验与结果/results/bench/image_conv1_opt_20261206/conv1_candidate.py `
  --baseline-src E:/codexproject/epv32_day10_rebuild/image10/src `
  --out E:/codexproject/conv1_opt_20261206/candidate
python -B 03_实验与结果/results/bench/image_conv1_opt_20261206/check_conv1_bytes.py `
  --candidate-src E:/codexproject/conv1_opt_20261206/candidate/src `
  --out E:/codexproject/conv1_opt_20261206/byte_check
python -B 03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/run_ab.py `
  --previous-src E:/codexproject/epv32_day10_rebuild/image10/src `
  --new-src E:/codexproject/conv1_opt_20261206/candidate/src `
  --out E:/codexproject/conv1_opt_20261206/ab
python -B 03_实验与结果/results/bench/image_conv1_opt_20261206/run_conv1_ab.py `
  --previous-src E:/codexproject/epv32_day10_rebuild/image10/src `
  --new-src E:/codexproject/conv1_opt_20261206/candidate/src `
  --out E:/codexproject/conv1_opt_20261206/conv1_ab
```

`conv1_candidate.py` 复制复核版构建目录，只替换 AutoTile 生成的 C，再重复原构建的编译/链接/objcopy 参数；权重头、板级驱动、RTL 和链接脚本均沿用复核版。它要求 baseline 是正式的 10×10 continuous/adaptive 构建。

## 固件身份

| 固件 | SHA-256 |
| --- | --- |
| 复核版图像固件 | `8d7165d7d5aafd08c79d1e50ed1cb8b1b1e2e4d403a179f8fcef6f8d9b8ea08a` |
| 采纳版图像固件 | `1fdc5d1106381c1be6b711ecee0a5dd13dc41109d2fc9379adfc8d9bcf68ca2a` |
| 采纳版常驻固件 | `36dc980034636b291e36ac8db4d1622636ef9574c909191793dffb3125e7933f` |

## 验证边界

- 已完成 PYNQ-Z2 实板单图、21,469 张正式常驻入口批量和独立非常驻候选批量。
- RTL 与位流未变，因此没有重复 Vivado 综合/布局布线；沿用报告的 13,314 LUT、5,110 寄存器、建立余量 +1.118 ns。
- 12×12 仍使用原 `wide_rgb-tiled` 首层，重建结果与采纳前逐字节相同。
- 正式构建 `auto` 只对 compact 10×10 启用首层 4×3；`-Conv1WideTile off` 可复现旧路径。
