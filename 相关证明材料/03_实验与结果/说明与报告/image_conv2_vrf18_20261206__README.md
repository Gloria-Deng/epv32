# 12×12 图像 conv2：可选 4×4 / 十八寄存器候选

## 结论

在隔离副本 `E:/codexproject/epv32_vrf18_work` 中完成 opt-in `wide_conv2_tile="4x4"`。conv2 的每个 4×4 输出 tile 使用：

- `v0..v15`：16 个像素累加器；
- `v16`：当前 tap / input-channel chunk 的权重；
- `v17`：乘数；
- 分配器 `spills=0`、`reloads=0`、`spill_slots=0`、`max_live=18`；生成 C 的 conv2 函数连 `at_spill` 声明都没有。

该路径只对项目 12×12 RGB 图像模型（conv1 输出 10×10×16，conv2 输出 8×8×16、3×3、stride 1、无 padding）开放。默认 `four-rows`、旧 `four-cols`（3×4）及首层 opt-in `4×3` 路径均保持原生成字节。

## 整固件 Icarus A/B

同一 `image12.mem`、同一正式十八寄存器 RTL（兼容副本仅移动 `mrun` 声明以兼容 Icarus）、同一 bench，只替换固件中的 AutoTile C：

| 指标 | four-rows 基线 | 4×4 候选 | 变化 |
|---|---:|---:|---:|
| conv2 周期 | 21,723 | 19,231 | **−2,492（−11.47%）** |
| 整图周期 | 42,285 | 39,793 | **−2,492（−5.89%）** |
| 权重 LVB 发射次数 | 864 | 576 | **−288（−33.33%）** |
| 权重读取字数 | 3,456 | 2,304 | −1,152 |
| bias LVB 发射次数 | 24 | 16 | −8 |
| multiplier LVB 发射次数 | 4 | 4 | 0 |
| conv2 活跃区标量读次数 | 2,768 | 2,464 | −304 |
| 固件 `.bin` 字节 | 36,892 | 36,216 | **−676** |

四个 4×4 tile 覆盖 8×8 输出，无尾条；每次 tile 有 9 次权重 LVB 静态指令，chunk 循环执行 4 次，共 `4×9×4×4=576` 次权重 LVB。bias 每 tile 一次，共 16 次；乘数每个输出通道组一次，共 4 次。

首轮分数 `3420861719, 3367549388, 9505`、镜像决定 `4097`、镜像周期 `0`、最终五分数 `3473431, 4291559398, 4290379724, 4291362744, 2424865` 与基线**逐项完全相同**。

原始证据：ab_metrics.json（ab_4x4/ab_metrics.json）、counts.txt（ab_4x4/counts.txt）、candidate.json（candidate.json）。

## 正确性与默认路径

- AutoTile 回归：**37 passed in 9.38s**，见 autotile_regression.txt（autotile_regression.txt）。
- 独立朴素 Python：直接从逻辑权重按 `(oy, ox, oc, ky, kx, ic)` 六重循环计算 conv2 期望，不调用 AutoTile reference 或生成调度；63 个输入（模型样本 + 32 随机 + 5 常量 + 2 极端交替）共 **64,512 字节，mismatch=0**。模型样本的 conv1 输入也由朴素 Python 计算。见 byte_check.json（byte_check/byte_check.json）。
- 默认路径 SHA-256 锁定：
  - 12×12 four-rows：`73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e`；
  - 12×12 four-cols / 3×4：`87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563`；
  - 首层 10×10 opt-in 4×3：`95e48f4778fc6003f52ec00da420ee3cf7561fd9bb72d43d2d38a0689c28e28b`。
- 当前默认生成 C 与采用基线的 C 做换行归一化后完全相等；候选 C 在 conv2 函数之前与默认 C 完全相同，仅 conv2 函数不同。权重头文件哈希不变。
- 机器码反汇编核验：conv2 中 288 个 VMAC4S 静态指令的目的寄存器集合恰为 `v0..v15`，权重寄存器均为 `v16`；16 个 VREQ4.RELU 的乘数均为 `v17`；同时存在目的 `v16` / `v17` 的 LVB。见 evidence.json（evidence.json） 与 candidate_disassembly.txt（candidate_disassembly.txt）。

## 复现

在隔离副本根目录执行：

```powershell
python -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
python 03_实验与结果/results/bench/image_conv2_vrf18_20261206/conv2_vrf18_candidate.py --baseline-src E:/codexproject/epv32_conv1_adopted_build12_v2_20261206/image10/src --out 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate
python 03_实验与结果/results/bench/image_conv2_vrf18_20261206/check_conv2_vrf18_bytes.py --baseline-src E:/codexproject/epv32_conv1_adopted_build12_v2_20261206/image10/src --candidate-src 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf18_20261206/byte_check
python 03_实验与结果/results/bench/image_conv2_vrf18_20261206/run_conv2_vrf18_ab.py --previous-src E:/codexproject/epv32_conv1_adopted_build12_v2_20261206/image10/src --new-src 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf18_20261206/ab_4x4
python 03_实验与结果/results/bench/image_conv2_vrf18_20261206/verify_artifacts.py
```

## Vivado 18 VRF 位流

在 PYNQ-Z2（xc7z020）上完成综合、布局布线与比特流生成：

| 指标 | 16 VRF 采纳版 | 18 VRF | 变化 |
|---|---:|---:|---:|
| Slice LUT | 13,314 | 14,029 | +715 |
| Slice 寄存器 | 5,110 | 5,363 | +253 |
| BRAM | 13 | 13 | 0 |
| DSP | 20 | 20 | 0 |
| 建立余量 WNS | +1.118 ns | **+0.633 ns** | −0.485 ns |
| 保持余量 WHS | +0.074 ns | **+0.069 ns** | −0.005 ns |

WNS/WHS 均通过。第一次手工构建遗漏正式生成件顶部的 `EPV_ENABLE_VREQ4_RELU` 宏，导致宽 conv2 超时；补回后旧 12×12 固件在新位流上恢复 42,143 周期，4×4 候选单图为 39,791 周期，常驻入口为 39,785 周期。诊断见 board_diagnosis.md（board_diagnosis.md）。

## PYNQ-Z2 实板验收与采纳

正式常驻入口在 30.303 MHz 下重跑 23,645 张八来源图片，每次核对 38 项，逐图零差异，正确数仍为 12,863。

| 项目 | 16 VRF bias 复用版 | 18 VRF 4×4 | 变化 |
|---|---:|---:|---:|
| conv2 每遍周期 | 21,585 | **19,227** | **−2,358（−10.93%）** |
| conv1 每遍周期 | 16,305 | 16,305 | 0 |
| pool+FC 周期 | 3,820 | 3,820 | 0 |
| 整图平均周期 | 42,142.58 | **39,784.58** | **−2,358（−5.60%）** |
| 整图 P95 周期 | 42,147 | **39,789** | **−2,358（−5.60%）** |
| 图像固件 | 36,888 B | 36,216 B | −672 B |
| 常驻固件 | 23,724 B | 23,056 B | −668 B |

所有图片的 conv2 与整图周期均下降，conv1 和 pool+FC 逐行不变。另测 333 个车辆裁剪，正确数仍为 13，38 项零差异，平均周期 42,142.32→39,784.32。较原版 48,282.58 周期，12×12 累计下降 **17.60%**。逐图结果（board_batch_4x4.csv） · 38 项对照（board_batch_4x4_vs_bias_compare.json） · 车辆裁剪（board_vehicle333_4x4_compare.json）

10×10 兼容性：同一份已采纳 10×10 固件在新 18 VRF 位流上重跑 21,469 张，38 项零差异，平均 38,042.86、P95 48,600，与旧位流同路径结果逐项相同。连续语音在新位流上 9,313 窗、111,756 分数、全部触发决定与电脑参考一致。10×10 对照（board_batch_10x10_compat_standalone_compare.json） · 连续语音（continuous_speech.txt）

**采纳决定**：同分数、所有图片周期下降、10×10 与语音回归通过、Vivado WNS/WHS 均通过，采纳 18 VRF 与 12×12 4×4 内核。10×10 继续使用原 4×3 首层与 3×4 第二层固件，只更换位流。

## 修改边界

本任务只修改 `02_验证与工具/tools/autotile/codegen.py`、`02_验证与工具/tools/autotile/tests/test_autotile.py`，并新增本结果目录；没有修改 RTL、flow、sw 或 tb。Icarus 的 RTL 副本由脚本生成，唯一逻辑外编辑是声明顺序移动，差异见 rtl_mrun_only.diff（rtl_mrun_only.diff）。

## 从本包复跑

本版实验使用本目录 `research_source` 中的 18 寄存器 RTL、指令模拟器和生成器。从解压目录运行下列命令即可得到本实验使用的旧 12×12 固件，后面三个命令分别用于生成候选、比较整数输出和执行 Icarus 仿真。工程复核（../image_conv1_4x4_20261206/ACCEPTANCE.md）

```powershell
$study = '03_实验与结果/results/bench/image_conv2_vrf18_20261206'
$work = 'E:/codexproject/epv32_reproduce18'
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks -WideConv2Tile four-rows -Conv1WideTile off -ReuseWideConv2Bias off -OutputDirectory "$work/previous"
python -B "$study/conv2_vrf18_candidate.py" --baseline-src "$work/previous/image10/src" --out "$work/candidate"
python -B "$study/check_conv2_vrf18_bytes.py" --baseline-src "$work/previous/image10/src" --candidate-src "$work/candidate" --out "$work/bytes"
python -B "$study/run_conv2_vrf18_ab.py" --previous-src "$work/previous/image10/src" --new-src "$work/candidate" --out "$work/sim"
```
