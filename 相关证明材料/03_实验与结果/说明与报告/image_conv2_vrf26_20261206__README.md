# 12×12 图像模型 conv2：可选 8×3 / 二十六寄存器候选

## 结论

在隔离副本 `E:/codexproject/epv32_vrf26_work` 中完成 opt-in `wide_conv2_tile="8x3"`。12×12 RGB 模型经 conv1 得到 10×10×16，conv2 输出 8×8×16。候选使用两个 8×3 tile 和一个 8×2 尾条，完整覆盖 64 个输出位置。

每个 8×3 tile 的物理寄存器布局：

- `v0..v23`：24 个像素累加器；
- `v24`：当前 tap / input-channel chunk 的权重；
- `v25`：乘数；
- 分配器 `spills=0`、`reloads=0`、`spill_slots=0`、`max_live=26`；生成 C 的 conv2 函数没有 `at_spill` 声明或 `epv_svb`。

尾条只使用 `v0..v15` 累加器，`v16..v23` 不参与该尾条。候选正确性与旧路径字节锁定均通过，但性能收益很小，且固件变大，**建议保留 4×4 默认路径，不采纳 8×3**。

## 整固件 Icarus A/B

同一 `image12.mem`、同一正式二十六寄存器 RTL、同一 bench，只替换固件中的 AutoTile C。RTL 仿真副本仅有既有的 `mrun` 声明顺序移动，见 rtl_mrun_only.diff（rtl_mrun_only.diff）。基线为已采纳的 12×12 4×4 固件。

| 指标 | 4×4 基线 | 8×3 候选 | 变化 |
|---|---:|---:|---:|
| conv2 周期 | 19,231 | 19,161 | **−70（−0.364%）** |
| 整图周期 | 39,793 | 39,723 | **−70（−0.176%）** |
| conv1 周期 | 16,304 | 16,304 | 0 |
| pool+FC 周期 | 3,847 | 3,847 | 0 |
| 权重 LVB 发射次数 | 576 | 432 | **−144（−25.00%）** |
| 权重读取字数 | 2,304 | 1,728 | −576 |
| bias LVB 发射次数 | 16 | 12 | −4 |
| multiplier LVB 发射次数 | 4 | 4 | 0 |
| conv2 活跃区标量读次数 | 2,464 | 2,812 | **+348** |
| 固件 `.bin` 字节 | 36,216 | 37,044 | **+828（+2.286%）** |

基线有四个 4×4 tile，候选有两个 8×3 tile 和一个 8×2 尾条。每个完整 tile 有 9 次权重 LVB 静态指令，chunk 循环执行 4 次、输出通道组 4 组。候选权重 LVB 为 `(2 + 1) × 9 × 4 × 4 = 432`，基线为 `4 × 9 × 4 × 4 = 576`。

首轮分数 `3420861719, 3367549388, 9505`、镜像决定 `4097`、镜像周期 `0`、最终五分数 `3473431, 4291559398, 4290379724, 4291362744, 2424865` 与基线逐项完全相同。候选少 70 个周期，但固件增加 828 字节，conv2 活跃区标量读增加 348 次；额外六条向量寄存器的面积成本也没有在本任务中评估，因此不建议替换 4×4。

原始证据：ab_metrics.json（ab_8x3/ab_metrics.json）、counts.txt（ab_8x3/counts.txt）、summary.json（summary.json）。

## 正确性与默认路径

- AutoTile 回归：**39 passed in 11.35s**，见 autotile_regression.txt（autotile_regression.txt）。
- 独立朴素 Python：直接从逻辑权重按 `(oy, ox, oc, ky, kx, ic)` 六重循环计算 conv2 期望，不调用 AutoTile reference 或生成调度；63 个输入（24 个模型样本 + 32 随机 + 5 常量 + 2 极端交替）共 **64,512 字节，mismatch=0**。模型样本的 conv2 输入也由朴素 Python conv1+ReLU 计算。见 byte_check.json（byte_check/byte_check.json）。
- 五条受保护路径与历史生成源码换行归一化后逐字节相等，SHA-256 均与历史值锁定，见 default_path_check.json（default_path_check.json）：
  - 12×12 four-rows：`73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e`；
  - 12×12 four-cols / 3×4：`87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563`；
  - 12×12 4×4：`916fcd33a555b9b7cffbb3a475aab7f2d74da6f059db864487b7195040ca4fc0`；
  - 10×10 6×3（含已采纳首层 4×3）：`ea028c5bc8b7f55135ca74d39d461619b5346b2d88fd3726a9406ed33a2b27f7`；
  - 10×10 首层 4×3：`95e48f4778fc6003f52ec00da420ee3cf7561fd9bb72d43d2d38a0689c28e28b`。
- 机器码反汇编核验：conv2 中 360 个 VMAC4S 静态指令的目的寄存器集合恰为 `v0..v23`，权重寄存器均为 `v24`；40 个 VREQ4.RELU 的目的寄存器集合恰为 `v0..v23`，乘数均为 `v25`；权重 LVB 静态指令 18 条，乘数 LVB 1 条。见 evidence.json（evidence.json） 与 candidate_disassembly.txt（candidate_disassembly.txt）。

## 复现

在隔离副本根目录执行：

```powershell
python -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
python 03_实验与结果/results/bench/image_conv2_vrf26_20261206/conv2_vrf26_candidate.py --baseline-src 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf26_20261206/candidate
python 03_实验与结果/results/bench/image_conv2_vrf26_20261206/check_conv2_vrf26_bytes.py --baseline-src 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate --candidate-src 03_实验与结果/results/bench/image_conv2_vrf26_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf26_20261206/byte_check
python 03_实验与结果/results/bench/image_conv2_vrf26_20261206/check_default_paths.py
python 03_实验与结果/results/bench/image_conv2_vrf26_20261206/run_conv2_vrf26_ab.py --previous-src 03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate --new-src 03_实验与结果/results/bench/image_conv2_vrf26_20261206/candidate --out 03_实验与结果/results/bench/image_conv2_vrf26_20261206/ab_8x3
python 03_实验与结果/results/bench/image_conv2_vrf26_20261206/verify_artifacts.py
```

## Vivado 26 VRF 位流

在 PYNQ-Z2（xc7z020）上完成综合、布局布线与比特流生成：

| 指标 | 20 VRF | 26 VRF | 变化 |
|---|---:|---:|---:|
| Slice LUT | 14,260 | 15,070 | +810 |
| Slice 寄存器 | 5,626 | 6,399 | +773 |
| BRAM | 13 | 13 | 0 |
| DSP | 20 | 20 | 0 |
| 建立余量 WNS | +1.800 ns | **+0.173 ns** | −1.627 ns |
| 保持余量 WHS | +0.027 ns | **+0.082 ns** | +0.055 ns |

WNS/WHS 均通过，但建立余量明显下降。候选只省 70 个整图周期（0.176%），固件增加 828 字节，标量读增加 348 次，同时增加 810 LUT 和 773 寄存器。成本与收益不相称，**决定不采纳，也不进入实板批量测试**。已采纳的 20 VRF 位流和 4×4 固件保持不变。

## 修改边界

本任务只修改 `02_验证与工具/tools/autotile/codegen.py`、`02_验证与工具/tools/autotile/tests/test_autotile.py`，并新增本结果目录。没有修改 RTL、flow、sw 或 tb。二十六寄存器 RTL/ISS/header 由并行 task-10 提供；A/B 直接使用隔离副本中的正式二十六寄存器 RTL。

## 从本包复跑

本版实验使用本目录 `research_source` 中的 26 寄存器 RTL、指令模拟器和生成器。生成 8×3 候选时，`--baseline-src` 可直接使用同包的 `03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate`。重新运行仿真得到同分数、整图少 70 周期。工程复核（../image_conv1_4x4_20261206/ACCEPTANCE.md）
