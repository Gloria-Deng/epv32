# 10×10 图像模型 conv2：可选 6×3 / 二十寄存器候选

## 结论

在隔离副本 `E:/codexproject/epv32_vrf20_work` 中完成 opt-in `wide_conv2_tile="6x3"`。10×10 RGB 模型经 conv1 得到 8×8×16，conv2 输出 6×6×16；两个 6×3 tile 完整覆盖输出，无尾条。

每个 tile 的物理寄存器布局：

- `v0..v17`：18 个像素累加器；
- `v18`：当前 tap / input-channel chunk 的权重；
- `v19`：乘数；
- 分配器 `spills=0`、`reloads=0`、`spill_slots=0`、`max_live=20`；生成 C 的 conv2 函数连 `at_spill` 声明都没有。

该选项只对项目 10×10 模型开放。旧 12×12 `four-rows`、12×12 `four-cols`（3×4）、12×12 4×4、首层 4×3 路径均通过归档源码逐字节锁定。

## 整固件 Icarus A/B

同一 `image10.mem`、同一正式二十寄存器 RTL、同一 bench，只替换固件中的 AutoTile C。RTL 仿真副本仅有既有的 `mrun` 声明顺序移动，见 rtl_mrun_only.diff（rtl_mrun_only.diff）。

| 指标 | 3×4 基线 | 6×3 候选 | 变化 |
|---|---:|---:|---:|
| conv2 周期 | 11,887 | 10,594 | **−1,293（−10.88%）** |
| 整图周期 | 23,647 | 22,354 | **−1,293（−5.47%）** |
| conv1 周期 | 8,747 | 8,747 | 0 |
| pool+FC 周期 | 2,600 | 2,600 | 0 |
| 权重 LVB 发射次数 | 432 | 288 | **−144（−33.33%）** |
| 权重读取字数 | 1,728 | 1,152 | −576 |
| bias LVB 发射次数 | 12 | 8 | −4 |
| multiplier LVB 发射次数 | 4 | 4 | 0 |
| conv2 活跃区标量读次数 | 1,528 | 1,373 | −155 |
| 固件 `.bin` 字节 | 33,940 | 33,468 | **−472（−1.39%）** |

基线有三个 tile（3×4、3×4、6×2 尾条），候选有两个 6×3 tile。每个 tile 有 9 次权重 LVB 静态指令，chunk 循环执行 4 次、输出通道组 4 组，因此基线 `3×9×4×4=432`，候选 `2×9×4×4=288`。

首轮分数 `233171436, 3722707948, 58384`、镜像决定 `769`、镜像周期 `0`、最终五分数 `4293525484, 917477, 262124, 4292739044, 4293132304` 与基线**逐项完全相同**。

原始证据：ab_metrics.json（ab_6x3/ab_metrics.json）、counts.txt（ab_6x3/counts.txt）、candidate.json（candidate.json）。

## 正确性与默认路径

- AutoTile 回归：**38 passed in 11.07s**，见 autotile_regression.txt（autotile_regression.txt）。
- 独立朴素 Python：直接从逻辑权重按 `(oy, ox, oc, ky, kx, ic)` 六重循环计算 conv2 期望，不调用 AutoTile reference 或生成调度；63 个输入（24 个模型样本 + 32 随机 + 5 常量 + 2 极端交替）共 **36,288 字节，mismatch=0**。模型样本的 conv2 输入也由朴素 Python conv1+ReLU 计算。见 byte_check.json（byte_check/byte_check.json）。
- 生成 C 的默认 10×10 路径与采纳基线换行归一化后完全相等；候选 C 在 conv2 函数之前与默认 C 完全相同，仅 conv2 函数不同。权重头文件哈希不变。
- 四个受保护路径的生成源码 SHA-256 均与历史值锁定，且与归档源码换行归一化后逐字节相等，见 default_path_check.json（default_path_check.json）：
  - 12×12 four-rows：`73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e`；
  - 12×12 four-cols / 3×4：`87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563`；
  - 12×12 4×4：`916fcd33a555b9b7cffbb3a475aab7f2d74da6f059db864487b7195040ca4fc0`；
  - 首层 10×10 opt-in 4×3：`95e48f4778fc6003f52ec00da420ee3cf7561fd9bb72d43d2d38a0689c28e28b`。
- 机器码反汇编核验：conv2 中 162 个 VMAC4S 静态指令的目的寄存器集合恰为 `v0..v17`，权重寄存器均为 `v18`；18 个 VREQ4.RELU 的乘数均为 `v19`；同时存在目的 `v18` / `v19` 的 LVB。见 evidence.json（evidence.json） 与 candidate_disassembly.txt（candidate_disassembly.txt）。

## 复现

在隔离副本根目录执行：

```powershell
python -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
python 03_实验与结果/results/bench/image_conv2_vrf20_20261206/conv2_vrf20_candidate.py --baseline-src E:/codexproject/epv32_conv1_adopted_build10_v2_20261206/image10/src --out 03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate
python 03_实验与结果/results/bench/image_conv2_vrf20_20261206/check_conv2_vrf20_bytes.py --baseline-src E:/codexproject/epv32_conv1_adopted_build10_v2_20261206/image10/src --candidate-src 03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf20_20261206/byte_check
python 03_实验与结果/results/bench/image_conv2_vrf20_20261206/check_default_paths.py
python 03_实验与结果/results/bench/image_conv2_vrf20_20261206/run_conv2_vrf20_ab.py --previous-src E:/codexproject/epv32_conv1_adopted_build10_v2_20261206/image10/src --new-src 03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf20_20261206/ab_6x3
python 03_实验与结果/results/bench/image_conv2_vrf20_20261206/verify_artifacts.py
```

## Vivado 20 VRF 位流

在 PYNQ-Z2（xc7z020）上完成综合、布局布线与比特流生成：

| 指标 | 18 VRF | 20 VRF | 变化 |
|---|---:|---:|---:|
| Slice LUT | 14,029 | 14,260 | +231 |
| Slice 寄存器 | 5,363 | 5,626 | +263 |
| BRAM | 13 | 13 | 0 |
| DSP | 20 | 20 | 0 |
| 建立余量 WNS | +0.633 ns | **+1.800 ns** | +1.167 ns |
| 保持余量 WHS | +0.069 ns | **+0.027 ns** | −0.042 ns |

WNS/WHS 均通过。6×3 候选常驻入口单图实测 22,366 周期，18 VRF 同入口为 23,652 周期；12×12 4×4 旧固件在新位流上仍为 39,785 周期。

## PYNQ-Z2 10×10 实板验收

正式常驻入口在 30.303 MHz 下重跑 21,469 张五来源图片，每次核对 38 项，逐图零差异，正确数仍为 11,788。

| 项目 | 18 VRF 3×4 | 20 VRF 6×3 | 变化 |
|---|---:|---:|---:|
| conv2 每遍周期 | 11,863 | **10,577** | **−1,286（−10.84%）** |
| conv1 每遍周期 | 8,748 | 8,748 | 0 |
| pool+FC 周期 | 2,609 | 2,609 | 0 |
| 整图平均周期 | 38,053.90 | **36,025.85** | **−2,028.05（−5.33%）** |
| 整图 P95 周期 | 48,614 | **46,042** | **−2,572（−5.29%）** |
| 单遍平均周期 | 23,654.10 | **22,368.10** | −5.44% |
| 两遍平均周期 | 48,609.64 | **46,037.64** | −5.29% |
| 图像固件 | 33,940 B | 33,468 B | −472 B |
| 常驻固件 | 23,832 B | 23,352 B | −480 B |

所有图片的 conv2 与整图周期均下降，conv1 和 pool+FC 逐行不变。逐图结果（board_batch_6x3.csv） · 38 项对照（board_batch_6x3_compare.json） · 周期汇总（board_cycle_summary.json）

12×12 兼容性：同一份 18 VRF 4×4 固件在新 20 VRF 位流上重跑 23,645 张和 333 个车辆裁剪，38 项均零差异，平均 39,784.58、P95 39,789，与 18 VRF 位流逐项相同。连续语音在新位流上 9,313 窗、111,756 分数、全部触发决定与电脑参考一致。12×12 对照（board_batch_12x12_compat_compare.json） · 车辆裁剪（board_vehicle333_12x12_compat_compare.json） · 连续语音（continuous_speech.txt）

**采纳决定**：同分数、所有 10×10 图片周期下降、12×12 与语音回归通过、Vivado WNS/WHS 均通过，采纳 20 VRF 与 10×10 6×3 内核。12×12 继续使用 4×4 固件，只更换位流。

## 修改边界与建议

本任务只修改 `02_验证与工具/tools/autotile/codegen.py`、`02_验证与工具/tools/autotile/tests/test_autotile.py`，并新增本结果目录；没有修改 RTL、flow、sw 或 tb。A/B 直接使用工作树中已由并行任务更新的正式二十寄存器 RTL。

**建议**：在正式二十寄存器 RTL 验收通过后，采纳 10×10 conv2 的 6×3 候选：同分数、同镜像决定，conv2 与整图周期均下降，固件更小，且所有默认路径保持字节不变。
