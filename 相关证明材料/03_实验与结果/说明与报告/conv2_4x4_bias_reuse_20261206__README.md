# 12×12 图像 conv2 4×4 bias 复用候选

## 结论

仿真和实板均通过，已采纳为 12×12 默认第二层。正式 20 VRF Icarus 整固件少 108 周期，PYNQ-Z2 实板每图少 92 周期；23,645 张和 333 个固定输入的 38 项均零差异。正式源码已接入，旧 12×12 恢复路径和 10×10 五份固件逐字节不变。

正式 20 VRF Icarus 整固件结果：

| 指标 | 正式基线 | v18 bias 复用候选 | 变化 |
|---|---:|---:|---:|
| conv2 周期 | 19,231 | 19,123 | **−108** |
| 整图周期 | 36,612 | 36,504 | **−108** |
| conv1 周期 | 13,123 | 13,123 | 0 |
| pool+FC 周期 | 3,847 | 3,847 | 0 |
| bias LVB 发射 | 16 | 4 | **−12** |
| 权重 LVB 发射 | 576 | 576 | 0 |
| 固件字节 | 37,096 | 37,100 | +4 |

十个分数、镜像决定和镜像周期逐项相同。独立朴素卷积 63 个输入、64,512 字节，mismatch=0。

## 基线与改动边界

用当前正式生成器参数重新生成基线 C：12×12 RGB、conv1 5×3、conv2 4×4、`reuse_wide_conv2_bias=False`。生成结果与 `E:/codexproject/epv32_20vrf_next10/day10_rebuild12/image10/src/autotile_cifar10_int8.c` 换行归一化后完全相等。

- 生成 C SHA-256：`da70ee878d8be7a8e7c798d7e8e804930fd2b5bc0bf27abfb4a37370e7e819ff`
- 正式归档 C 原始字节 SHA-256：`2fc4d89ea97a5af18223a128ca9d38c3d16f8c58e113297657d4f5b6c4339e4c`，差异仅来自换行
- 正式固件 SHA-256：`039b88bf0fa1ffd3e97e1c929685100d4d7c9b6552ab592a44adefb5fb658616`

实验副本只改 codegen_minimal.diff（codegen_minimal.diff） 中的三处：允许 19 寄存器路径不声明 spill 缓冲；4×4 conv2 接收 bias 复用；把 bias 固定到 v18。生成 C 的相对差异只有 conv2_c.diff（conv2_c.diff） 中的两行语义变化：bias LVB 移出空间 tile 循环，首个累加器从 v18 复制。

候选寄存器：

- v0..v15：16 个像素累加器；
- v16：权重；
- v17：乘数；
- v18：bias，每个输出通道组载入一次；
- 分配器配置 19 个寄存器，`spills=0`、`reloads=0`、`spill_slots=0`。

任务描述预估 `max_live=19`，分配器真实结果是 **18**。bias 在首个累加器复制后死亡，早于首次权重 LVB，因此峰值同时存活数不会达到 19。v18 已固定并实际使用，不能把真实结果写成 19。按 lead 确认，不为凑数添加 self-copy 或重排指令。

机器码反汇编核验：288 个 VMAC4S 静态指令的目的寄存器恰为 v0..v15，权重均为 v16；16 个 VREQ4.RELU 的乘数均为 v17；存在目的 v16、v17、v18 的 LVB。见 evidence.json（evidence.json）。

## 正确性

独立朴素 Python 直接从逻辑权重按 `(oy, ox, oc, ky, kx, ic)` 六重循环计算 conv2，不调用 AutoTile reference 或生成调度。63 个输入包括 24 个模型样本、32 个随机输入、5 个常量输入和 2 个极端交替输入；模型样本的 conv1 输入也由朴素 Python 计算。原生 19 寄存器字节模型执行候选 C，64,512 字节零差异。见 byte_check.json（byte_check/byte_check.json）。

整固件十个分数：

- 首轮：`3420861719, 3367549388, 9505`
- 镜像决定：`4097`，镜像周期 `0`
- 最终：`3473431, 4291559398, 4290379724, 4291362744, 2424865`

两臂逐项相同。见 ab_metrics.json（ab/ab_metrics.json） 和 counts.txt（ab/counts.txt）。

## PYNQ-Z2 实板验收

同一块 PYNQ-Z2、30.303 MHz，使用正式 20 VRF 位流和正常常驻入口。候选位流目录为 `03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz`，只替换图像与常驻固件，RTL 和位流不变。

| 输入 | 正确数 | 38 项差异 | conv2 | 整图平均 | 整图 P95 | 每图整图变化 |
|---|---:|---:|---:|---:|---:|---:|
| 23,645 张八来源 | 12,863 | 0 | 19,227→19,135 | 36,603.58→36,511.58 | 36,608→36,516 | −92 |
| 333 个固定车辆 | 13 | 0 | 19,227→19,135 | 36,603.32→36,511.32 | 36,606→36,514 | −92 |

全部 23,645 张的 conv2 和整图周期都恰好减少 92，conv1 和 pool+FC 逐行不变。实板结果与 Icarus EX 活跃区的 −92 一致；Icarus 固件计数口径的 −108 不当作板端收益。图像固件 37,100 B，常驻固件 23,940 B，可用栈 17,580 B，均在现有 48 KiB RAM 内。

逐图结果见 board_23645.csv（board_23645.csv） 和 board_333.csv（board_333.csv），38 项比较见 compare_23645.json（compare_23645.json） 和 compare_333.json（compare_333.json）。

## 正式接入与兼容性

- `02_验证与工具/tools/autotile/codegen.py` 增加 19 寄存器配置，4×4 conv2 的 bias 固定 v18；旧 18 寄存器 4×4 路径保留。
- `02_验证与工具/flow/pynq_z2/build.py` 仅在 12×12 且首层为 5×3 时自动启用 bias 复用；`-Conv1WideTile off` 仍恢复旧程序，`-ReuseWideConv2Bias off` 可显式关闭。
- 默认 12×12 重建的图像固件与实板候选逐字节相同；旧 12×12 和 10×10 的五份程序分别与 `image_night12_vrf20_compat_30mhz`、`image10_conv1_4x4_30mhz` 全部逐字节相同，见 firmware_compare.json（firmware_compare.json）。
- AutoTile 回归 40/40 通过。正式源码差异见 integrated_source.diff（integrated_source.diff）。

## 周期分解

对两臂再次做逐周期分类，所有守恒检查通过：

| conv2 活跃区分类 | 基线周期 | 候选周期 | 变化 |
|---|---:|---:|---:|
| 权重 LVB | 3,456 | 3,456 | 0 |
| bias+multiplier LVB | 120 | 48 | −72 |
| 标量输入读取 | 4,048 | 4,048 | 0 |
| VMAC4S | 9,216 | 9,216 | 0 |
| 量化、ReLU、写回 | 512 | 512 | 0 |
| 其它 | 1,707 | 1,687 | −20 |
| 活跃区合计 | 19,059 | 18,967 | −92 |

bias LVB 减少直接省 72 个活跃周期。编译器还少生成 8 条其它指令和 12 个栈访问，活跃区再省 20 周期。固件周期计数口径的变化为 −108，与 conv2 ELF 活跃区 −92 相差 16 周期；两种口径分别记录，不混用。见 profile_baseline/profile.json（profile_baseline/profile.json）、profile_candidate/profile.json（profile_candidate/profile.json） 和 summary.json（summary.json）。

## 文件

- summary.json（summary.json）：结论、关键数字、建议。
- candidate.json（candidate.json）：生成器参数、分配器结果、固件哈希。
- evidence.json（evidence.json）：机器码寄存器、字节检查、A/B 和周期分解。
- baseline_reproduced.c（baseline_reproduced.c）：复现的正式基线 C。
- candidate_generated.c（candidate_generated.c）：候选生成 C。
- candidate_firmware.bin（candidate_firmware.bin）：候选固件，37,100 B，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`。
- board_23645.csv（board_23645.csv）、board_333.csv（board_333.csv）：正式重建固件的实板逐图结果。
- compare_23645.json（compare_23645.json）、compare_333.json（compare_333.json）：38 项逐图比较。
- firmware_compare.json（firmware_compare.json）：默认 12×12、旧 12×12 和 10×10 的字节比较。
- integrated_source.diff（integrated_source.diff）：正式源码接入差异。
- conv2_bias_reuse_candidate.py（conv2_bias_reuse_candidate.py）：复现基线、生成候选、编译固件。
- check_conv2_bias_reuse_bytes.py（check_conv2_bias_reuse_bytes.py）：63 探针独立字节检查。
- run_conv2_bias_reuse_ab.py（run_conv2_bias_reuse_ab.py）：正式 20 VRF 整固件 A/B。
- profile_conv2.py（profile_conv2.py）：逐周期分类。
- verify_artifacts.py（verify_artifacts.py）：机器码核验并重新生成摘要。
- research_source/tools/autotile/codegen.py（research_source/tools/autotile/codegen.py）：最小改动实验副本。
- rtl_mrun_only.diff（rtl_mrun_only.diff）：Icarus 兼容副本唯一 RTL 差异，仅移动 `mrun` 声明。

原始日志保存在 `candidate_build.log`、`byte_check.log`、`ab_run.log`、`ab/baseline/simulation.log`、`ab/candidate/simulation.log`、`profile_baseline.log`、`profile_candidate.log` 及两个 profile 目录。

## 复现命令

在 `01_项目源库_整合版` 下执行。基线固件目录须已存在。

```powershell
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/conv2_bias_reuse_candidate.py --baseline-src E:/codexproject/epv32_20vrf_next10/day10_rebuild12/image10/src --out E:/codexproject/epv32_conv2_bias_reuse_20261206/candidate
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/check_conv2_bias_reuse_bytes.py --baseline-src E:/codexproject/epv32_20vrf_next10/day10_rebuild12/image10/src --candidate-src E:/codexproject/epv32_conv2_bias_reuse_20261206/candidate --out 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/byte_check
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/run_conv2_bias_reuse_ab.py --previous-src E:/codexproject/epv32_20vrf_next10/day10_rebuild12/image10/src --new-src E:/codexproject/epv32_conv2_bias_reuse_20261206/candidate --out 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/ab
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/epv32_20vrf_next10/day10_rebuild12/image10/src --out 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_baseline
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_conv2.py --src E:/codexproject/epv32_conv2_bias_reuse_20261206/candidate --out 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/profile_candidate
python -B 03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/verify_artifacts.py
```

## 集成注意

正式接入已完成。正常 12×12 构建默认生成 `wide-4x4-bias-reuse`；旧 12×12 使用 `-Conv1WideTile off`，10×10 仍为 `wide-6x3`，两者五份固件均与接入前逐字节相同。正式提交包和首页文案尚未重建，避免把新采纳配置误写成已进入送验 ZIP。
