# 8×4 卷积第一次算错的位置

## 决定

淘汰 8×4 候选，不修改正式生成器、正式分配器、RTL、软件或固件。

原因有两项，任意一项都足以淘汰：

1. 它会算错。首个错误来自第二层 `q` 循环回边的向量寄存器存活值和溢出槽，而不是输入读取、VMAC 算术或量化公式。
2. 即使把正确性放一边，实测第二层固件窗口从 19,123 周期增至 89,054 周期，整图从 36,504 增至 106,433 周期，固件增加 2,492 B，卷积栈帧增加 400 B。

现行正式生成器不接受 `8x4`。同一组正式参数传入 `wide_conv2_tile="8x4"` 时，正式 `codegen.py` 在 tile 查表处抛 `KeyError: '8x4'`；把研究副本的 8×4 向量操作交给正式分配器，也会抛 `AllocationError`。因此这个问题不会从现有正式入口触发，没有修正式分配器的依据。

## 输入和比较口径

- 输入：`03_实验与结果/results/bench/image_resolution_20261205/image12.mem`，108 个 32 位字，即同一张真实 12×12 RGB 输入。
- 输入 SHA-256：`a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a`。
- 正式 4×4 基线与 8×4 研究候选使用同一输入、同一 RTL、同一仿真台。
- 逐层调试固件关闭可选镜像第二遍，只保留原始 12×12 一遍；周期和空间成本另用未插入调试代码的原始固件测量。
- 所有周期均为 Icarus 中真实固件执行窗口，不是 `02_验证与工具/tools/autotile/search.py` 的静态代价。本轮没有上板。

## 第一次不等输出

| 层 | 比较数 | 不等数 | 第一个不等位置 | 正式值 | 8×4 值 |
|---|---:|---:|---|---:|---:|
| conv1 输出 | 1,600 B | 0 | 无 | 一致 | 一致 |
| conv2 32 位累加器 | 512 个 | 32 个 | oc 组 0，`(y=2,x=0)`，通道 0，flat 64 | -1,341 | -1,647,585,910 |
| conv2 再量化/ReLU | 1,024 B | 314 B | `(y=2,x=0)`，通道 1，flat 257 | 0 | 127 |
| 四象限池化 | 128 B | 95 B | flat 1，即第一象限通道 1 | 24 | 127 |
| 十类分数 | 10 个 | 10 个 | 类别 0 | 23 | -128 |

32 个错误累加器全部集中在两个像素位置：`(y=2,x=0)` 和 `(y=3,x=7)`，每个位置的 16 个输出通道都错。十类分数为：

```text
正式：[23, 53, -26, -53, -52, -71, -72, -56, 33, 37]
8×4：[-128, -128, 70, 59, -78, 104, -44, -88, -83, -128]
```

正式基线的 conv1、conv2 输出与项目整数参考逐元素一致；池化结果也与四象限最大值加均值的标量公式一致。

## 动态首错和寄存器写回

最终输出首错在 `(y=2,x=0)` 通道 0，但真正第一次算错更早，发生在第二层 `q=1`、第一个 tap 的 pixel 16：

- pixel 16 的正确进入值为 `3491`，实际从 `v15` 读到 `1944`。
- `1944` 恰好是 pixel 31 在 `q=0` 结束时的值。
- 这说明 `q` 循环回到下一遍时，pixel 16 没有重新载入自己的累加器，而是直接使用了物理 `v15` 中上一遍最后留下的 pixel 31。
- 随后 pixel 16 的第一次 VMAC 结果写回 `v15`，再执行 `SVB(v15, 240)`，把错误值写入 pixel 16 的溢出槽 15。
- pixel 31 在同一个 `q=1` tap 从槽 14 重载时得到 `-22298619`，正确值为 `1944`。槽 14 已被本轮 tap 0 的 `SVB(v16, 224)` 覆盖。

576 次 VMAC 的逐条检查结果：

- 标量输入与正式 conv1 输出逐一一致，首个输入不一致不存在。
- 用捕获到的旧累加器、标量输入和权重重新计算，576 次 VMAC 结果全部与 RTL 写回值一致。
- 首个状态不一致只出现在 pixel 16 和 pixel 31，均为 `q=1,tap=0,channel=0`。

因此这是循环间存活值错误，不是“算得慢但算得对”。

## 生成代码中的原因

研究候选固定使用 `weight=v16`、`multiplier=v17`、`bias=v18`，32 个像素累加器在 19 个配置寄存器内溢出。分配器只静态扫描了一遍展开后的 `q` 循环体，没有把循环回边纳入存活值分析。

关键代码均见 candidate_original.c（candidate_original.c）：

- 第 476–510 行：`q` 循环和第一个 tap。第 509 行 `epv_svb(16, 224, at_spill)` 在本轮权重装入前，把当前 `v16` 写入槽 14。第一轮时 `v16` 还是 pixel 31，所以这次写回偶然正确；从第二轮起 `v16` 是上一轮权重，于是覆盖 pixel 31 的槽 14。
- 第 511–527 行：pixel 0–15 的 VMAC。pixel 16 的第一次使用在第 527 行，前面没有 `LVB` 把它从槽 15 恢复。分配器错误地认为 pixel 16 仍在 `v15`。
- 第 528–530 行：pixel 16 使用后被写入槽 15，随后才恢复 pixel 17。
- 第 571–573 行：pixel 31 从槽 14 重载，读到的已经是本轮权重。

静态分配报告为 158 次溢出、158 次重载、16 个溢出槽。槽 14 和槽 15 的地址本身没有算错；错误发生在循环回边后“哪个值还在寄存器里”和“槽 14 被谁覆盖”。

## 是否影响现行生成器

不影响现行正式生成器，因为现行入口到不了这段研究代码。

- 正式 `codegen.py` 的 8×4 路径不存在；相同正式参数得到 `KeyError: '8x4'`。
- 正式 `regalloc.py` 处理研究 8×4 操作时得到 `AllocationError: internal error: bias_1 was not allocated`。
- 正式 4×4 生成 C 与正式固件中的 C 逐字节一致，正式 40 项 AutoTile 回归保持通过。
- 本轮没有修改正式 `01_设计源码/rtl/`、`02_验证与工具/tools/`、`01_设计源码/sw/` 或固件。

## 周期和空间成本

原始未插桩固件的独立重测结果见 cost_summary.json（cost_summary.json），两项逐周期分解检查全部通过。

| 指标 | 正式 4×4 | 8×4 | 变化 |
|---|---:|---:|---:|
| conv2 固件周期 | 19,123 | 89,054 | +69,931 |
| conv2 EX 活跃区 | 18,967 | 81,095 | +62,128 |
| 整图周期 | 36,504 | 106,433 | +69,929 |
| 图像固件 | 37,100 B | 39,592 B | +2,492 B |
| conv2 本地栈帧 | 96 B | 496 B | +400 B |
| 输入标量读取 | 2,304 | 1,920 | -384 |
| 权重 LVB | 576 | 288 | -288 |
| 栈标量读 | 148 | 7,077 | +6,929 |
| 栈标量写 | 108 | 1,410 | +1,302 |

8×4 的 conv2 周期是正式 4×4 的约 4.66 倍。读取复用省下的 384 次输入读取和 288 次权重 LVB，完全被溢出、重载、地址计算和写回抵消。没有测量“修正确认后的 8×4 周期”，因为正确版本不存在，且正式入口不可触发；不把静态 158 次溢出次数换算成芯片周期。

## 复现

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_conv2_8x4_debug/build_debug.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_conv2_8x4_debug/run_debug.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_conv2_8x4_debug/analyze_trace.py
```

独立重测未插桩固件周期：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --out E:/codexproject/day11_conv2_8x4_debug/profile_baseline
python -X utf8 -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/day11_conv2_8x4_debug/candidate_original --out E:/codexproject/day11_conv2_8x4_debug/profile_candidate
```

临时构建全部位于 `E:/codexproject/day11_conv2_8x4_debug`。逐层调试固件为了放入 48 KiB RAM，复用了未参与正常推理的参考缓冲 `l1r/l2r/pfr`；这只影响调试构建，不影响周期测量所用的原始固件。

## 文件

| 文件 | 内容 |
|---|---|
| comparison.json（comparison.json） | 同一输入逐层原始比较、十类分数和符号地址 |
| root_cause.json（root_cause.json） | 576 次 VMAC 检查、首个状态分歧和生成代码片段 |
| baseline/layers.json（baseline/layers.json） | 正式 4×4 的 conv1、conv2、池化、十类分数和原始累加器 |
| candidate/layers.json（candidate/layers.json） | 8×4 的逐层原始结果 |
| candidate/svb_trace.csv（candidate/svb_trace.csv） | 8×4 的 SVB/LVB、实际 RAM 写回和 VMAC 跟踪 |
| build_report.json（build_report.json） | 生成代码、正式入口失败和固件哈希 |
| cost_summary.json（cost_summary.json） | 独立重测的周期、空间和读取次数 |
| build_debug.py（build_debug.py） | 复现研究候选并构建逐层调试固件 |
| run_debug.py（run_debug.py） | 运行同一真实输入并导出逐层原始结果 |
| analyze_trace.py（analyze_trace.py） | 从 VMAC 跟踪定位首个状态分歧 |

## 未解决项

- 没有上板复测 8×4；该候选已淘汰，不需要上板。
- 没有修正式分配器；正式入口不可触发，修它没有当前收益。
- 如果未来重新开放 8×4，需要先让分配器理解 `q` 循环回边，或改变生成结构避免跨 `q` 保留 32 个累加器；随后仍须重新证明正确性、周期和空间成本。
