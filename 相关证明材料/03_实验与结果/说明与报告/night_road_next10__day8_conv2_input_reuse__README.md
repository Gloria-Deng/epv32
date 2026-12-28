# 第 8 天：20 VRF 第二层输入与权重复用候选

本日先对已复用 bias 的正式 20 VRF 固件重测第二层，再统计输入读取重复，最后只尝试一个 8×4 输出 tile 候选。候选仍在 19 个配置寄存器内分配，通过溢出使用 32 个累加器，没有扩展物理寄存器文件。

## 结论：候选淘汰，不上板

8×4 候选把输入读取从 2,304 降到 1,920，把权重 LVB 从 576 降到 288，符合理论预测。但 32 个累加器在 19 个寄存器内产生大量溢出，第二层固件周期从 19,123 增至 89,054，十分数也发生变化。该候选既没有正确性，也没有性能收益，按任务要求停止，不运行 PYNQ。正式 4×4 bias 复用固件保持不变。

## 正式固件重测

被测固件为 `E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src/firmware.bin`，37,100 B，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`，与正式提交包一致。

| 口径 | 周期 |
|---|---:|
| Icarus conv2 固件窗口 | 19,123 |
| Icarus conv2 EX 活跃区 | 18,967 |
| 既有 PYNQ-Z2 conv2 | 19,135 |
| Icarus 整图 | 36,504 |

EX 活跃区分类：

| 类别 | 周期 | 停等 |
|---|---:|---:|
| 权重 LVB | 3,456 | 2,880 |
| bias/multiplier LVB | 48 | 40 |
| 输入标量读取 | 4,048 | 1,744 |
| VMAC4S | 9,216 | 0 |
| 量化、ReLU、写回 | 512 | 0 |
| 其它 | 1,687 | 79 |
| 合计 | 18,967 | 4,743 |

19 项逐周期守恒检查全部通过。正式板端 19,135 与 Icarus 固件窗口相差 12 周期，本日不把仿真分类比例强行对应到板端。

## 输入读取重复

2,304 次输入标量读取只访问 400 个不同的 32 位字：

- 256 个字读取 4 次；
- 128 个字读取 8 次；
- 16 个字读取 16 次；
- 重复读取共 1,904 次，重复读取对应的停等上界约 1,422.75 周期。

重复主要来自空间 tile 重叠和四个输出通道组重复读取同一输入。理论最大收益不能直接把 1,904 次重复全部消除，因为保存这些输入需要额外寄存器或栈访问。

## 唯一候选：8×4 tile，19 寄存器内溢出

候选保持首层 5×3、第二层 4×4 卷积核、20 个物理 VRF 和旧指令编码，只把第二层输出 tile 从 4×4 改为 8×4：

- 8×8 输出由两个 8×4 tile 覆盖，不再使用四个 4×4 tile。
- 每个 tile 使用 10×6 输入窗口。
- 32 个像素累加器在 19 个配置寄存器内由分配器溢出；权重 v16、乘数 v17、bias v18 固定。
- 没有引入 v19 以上的寄存器，也没有改 RTL 或位流。

改动前的理论上限：

| 项目 | 正式 4×4 | 8×4 候选 | 理论收益 |
|---|---:|---:|---:|
| 输入读取 | 2,304 | 1,920 | 384 次 |
| 权重 LVB | 576 | 288 | 288 次 |
| 周期上限 | | | 2,496 |

2,496 周期是未计溢出、地址计算和循环开销的上限。实际分配结果为 158 次静态溢出和 158 次静态重载，16 个溢出槽位。

## 仿真结果

| 指标 | 正式 4×4 | 8×4 候选 | 变化 |
|---|---:|---:|---:|
| conv2 固件周期 | 19,123 | 89,054 | +69,931 |
| conv2 EX 活跃区 | 18,967 | 81,095 | +62,128 |
| 整图周期 | 36,504 | 106,433 | +69,929 |
| 图像固件 | 37,100 B | 39,592 B | +2,492 B |
| conv2 本地栈帧 | 96 B | 496 B | +400 B |
| 输入读取 | 2,304 | 1,920 | -384 |
| 权重 LVB | 576 | 288 | -288 |
| 栈标量读 | 148 | 7,077 | +6,929 |
| 栈标量写 | 108 | 1,410 | +1,302 |

分类变化：

- 权重 LVB 周期 3,456 → 1,728，节省 1,728。
- 输入读取周期 4,048 → 3,552，节省 496。
- 但量化、ReLU、写回类从 512 增至 28,832，增加 28,320。
- 其它类从 1,687 增至 37,719，增加 36,032。
- 溢出和重载完全抵消并远超读取复用收益。

十分数也未通过：首个 `score0` 从 3,420,861,719 变为 994,476,160，镜像决定从 4,097 变为 8,705，五个最终分数全部不同。因此候选不能进入实板比较。

## 正确性与正式代码边界

- 研究副本的 4×4 生成 C 与正式 C 逐字节一致，确保候选差异只来自 8×4 路径。
- 候选 C 在 conv2 之前的前缀与正式 C 完全一致。
- 正式 `02_验证与工具/tools/autotile` 未修改，40 项回归全部通过。
- 本日没有修改正式 RTL、生成器、固件、分类器或道路入口。
- 研究差异保存在 codegen.diff（codegen.diff） 和 regalloc.diff（regalloc.diff），仅用于记录失败候选。

## 下一步

第 9 天不再继续这项 8×4 溢出方案。道路部分没有合格新组合，且仍缺独立夜间拍摄组和无车图，因此保留现行正式道路入口。芯片部分没有采纳内核改动，不需要重跑 23,645 张和 333 个输入的完整实板回归；第 10 天只做正式包的独立解压、重建和正常入口复核。

## 文件

| 文件 | 内容 |
|---|---|
| profile_baseline/profile.json（profile_baseline/profile.json） | 正式 bias 复用固件逐周期分解 |
| input_read_analysis.json（input_read_analysis.json） | 输入地址重复与 8×4 理论上限 |
| candidate.json（candidate.json） | 候选生成、分配和固件信息 |
| profile_candidate/profile.json（profile_candidate/profile.json） | 8×4 候选逐周期分解 |
| comparison.json（comparison.json） | 正式与候选的周期、大小、栈和分数比较 |
| codegen.diff（codegen.diff） | 8×4 生成路径差异 |
| regalloc.diff（regalloc.diff） | 固定寄存器与溢出分配支持差异 |
| logs_autotile_tests.txt（logs_autotile_tests.txt） | 正式 AutoTile 40 项回归 |

## 复算命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --out 03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/profile_baseline
python -B 03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/analyze_input_reads.py
python -B 03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/build_candidate.py --baseline-src E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --out E:/codexproject/epv32_day8_conv2_8x4_spill20/src
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/epv32_day8_conv2_8x4_spill20/src --out 03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/profile_candidate
python -B 03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/compare_profiles.py
python -B -m pytest -p no:cacheprovider -q 02_验证与工具/tools/autotile/tests
```
