# 第 11 天：36 项第二层权重缓冲原型

## 结论：暂缓

同输入 Icarus 整固件对照已通过。第二层从 19,123 周期降到 17,395，整图从 36,504 降到 34,776，均减少 1,728 周期。第二层减少 9.04%，整图减少 4.73%。这不是由静态读取次数推算的速度，而是 RTL 仿真实测周期。

Vivado 同约束候选增加 1,419 LUT（9.99%）和 4,673 FF（83.06%），BRAM 不减少，保持余量略降。36×128 b 数据阵列本次仍落成 FF，没有成为分布式 RAM。4.73% 的整图周期收益不足以抵消当前面积代价，且未上板，因此暂缓接入正式版本。

缓冲保持正式 4×4 次序、16 个输出累加器、20 个物理 VRF 和原固件不变。576 次权重 LVB 指令都保留，其中 432 次命中、144 次未命中；真正读取的权重字从 2,304 降到 576。逐层输出和十个整数分类分数逐项相同。

Vivado 资源、时钟和采用决定见下方最终表；本任务没有上板，板端历史对照仍为第二层 19,135、八来源整图均值 36,511.58。

## 读取复用核实

先运行 `python -X utf8 -B 03_开发复现/分析第二层读取复用.py`，原始输出保存在 logs_read_reuse.txt（logs_read_reuse.txt）。

- 权重 LVB 共 576 次，涉及 144 个不同起址。
- 容量 36 项时命中 432 次，这些命中在原固件中对应 2,160 个等待周期。
- 全部起址除以 16 的余数为 12。
- 4 个输出通道组，每组 36 个连续 16 B 向量；每个地址读取 4 次，即首次填入后跨 3 个后续空间 tile 复用。

原等待 2,160 周期不能直接当成净收益。原命中 LVB 每次共 6 个活跃周期、停等 5 周期；候选命中每次共 2 周期、停等 1 周期，所以每次净省 4 周期，432 次共省 1,728 周期。

## 实现

研发副本只改 research_rtl/epv32_epv.v（research_rtl/epv32_epv.v），新增 research_rtl/epv32_wbuf36.v（research_rtl/epv32_wbuf36.v）。完整差异见 epv32_epv.diff（epv32_epv.diff）。

- 36 项，每项 128 bit，总容量 4,608 bit。有效位复位，数据条目不复位，意图让综合器推断分布式 RAM；未有效条目的上电未知值不会被读取。本次 Vivado 实际仍将数据阵列落成 FF，见资源表。
- 每组记录真实起址。地址减组起址后除以 16 直接得到 0..35 的索引，不做 36 路并行标签比较。
- 只拦截起址低四位为 `4'hc` 的 LVB。正式第二层权重正好满足这一条件；bias、乘数和普通 LVB 走原路径。
- 第一次请求仍经过 `epv32_core.v` 原有的地址和 PMP 预检。命中只省掉后续 4 次数据总线访问，不绕过异常检查。
- 未命中沿用原 4 次字访问和 16 B 拼接，在最后完成拍填入缓冲，不增加填充周期。
- 换组在首个请求拍更新组起址并清有效位，不增加周期。
- 任何 SVB 开始时清空缓冲，覆盖运行时重载权重。硬件复位清空有效位和组起址，覆盖替换固件后重新启动。
- `EPV_WBUF36_ENABLE` 是编译期开关。关闭时综合回原逻辑，固件和指令编码不变。

`01_设计源码/rtl/epv32_core.v` 不需要改等待逻辑：原有 `o_done/o_busy` 握手已经能让单拍命中正常退休。`02_验证与工具/tools/autotile/codegen.py` 也不需要改：缓存对 LVB 透明，正式 4×4 生成 C 和固件逐字节不变。研发副本的 codegen.diff（codegen.diff） 为空，正式 AutoTile 回归 40/40 通过，见 logs_autotile_tests.txt（logs_autotile_tests.txt）。

## 同输入 RTL 仿真

输入为 `image12.mem`，SHA-256 `a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a`。两臂使用同一份 37,100 B 固件，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`。

| 指标 | 基线 | 候选 | 变化 |
|---|---:|---:|---:|
| conv1 周期 | 13,123 | 13,123 | 0 |
| 第二层周期 | 19,123 | 17,395 | -1,728 |
| pool+FC 周期 | 3,847 | 3,847 | 0 |
| 整图周期 | 36,504 | 34,776 | -1,728 |
| 第二层活跃周期 | 18,967 | 17,239 | -1,728 |
| 第二层停等周期 | 4,743 | 3,015 | -1,728 |
| 权重 LVB 指令 | 576 | 576 | 0 |
| 权重内存字 | 2,304 | 576 | -1,728 |
| 权重命中 | 0 | 432 | +432 |
| 权重未命中 | 576 | 144 | -432 |
| 填充 | 0 | 144 | +144 |
| 换组 | 0 | 4 | +4 |

每个权重事件的周期、停等、命中、组号和组内索引见 weight_event_comparison.csv（weight_event_comparison.csv）。基线第二层 19,123 和整图 36,504 与任务给出的 Icarus 旧对照完全一致。

逐周期分类：

| 第二层类别 | 基线周期 | 候选周期 | 变化 |
|---|---:|---:|---:|
| 权重 LVB | 3,456 | 1,728 | -1,728 |
| bias/乘数 LVB | 48 | 48 | 0 |
| 输入标量读取 | 4,048 | 4,048 | 0 |
| VMAC4S | 9,216 | 9,216 | 0 |
| 量化、ReLU、写回 | 512 | 512 | 0 |
| 其它 | 1,687 | 1,687 | 0 |
| 合计 | 18,967 | 17,239 | -1,728 |

## 正确性

- `l1a` 1,616 B 和 `l2a` 1,040 B 逐字相同，差异均为 0。原始转储在 `sim/baseline/` 和 `sim/candidate/`。
- 最终十个 int16 分数相同：`23, 53, -26, -53, -52, -71, -72, -56, 33, 37`。
- 首轮三个分数、镜像决定 4,097、镜像周期 0 相同。
- 所有周期、指令、停等、事件数和地址守恒检查通过，见 `sim/comparison.json`。
- EPV 定向测试覆盖起址余 12、16 B 拼接、组内偏移 16、组间偏移 576、返回旧组、SVB 重载，以及复位后替换固件内容，全部通过，见 logs_wbuf36_epv_test.txt（logs_wbuf36_epv_test.txt）。

## 资源、时钟与决定

Vivado 2026.1 两臂使用同一份固件、同一 PYNQ-Z2 板卡定义和 `xc7z020clg400-1`，请求时钟 30.303 MHz，布线后约束周期 33.000 ns。原始报告在 `vivado/baseline/` 和 `vivado/candidate/`，机器可读汇总在 vivado/summary.json（vivado/summary.json）。

| 指标 | 基线 | 候选 | 变化 |
|---|---:|---:|---:|
| Slice LUT | 14,211 | 15,630 | +1,419（+9.99%） |
| Slice FF | 5,626 | 10,299 | +4,673（+83.06%） |
| BRAM tile | 13 | 13 | 0 |
| WNS @30.303 MHz | +1.932 ns | +1.970 ns | +0.038 ns |
| WHS @30.303 MHz | +0.098 ns | +0.081 ns | -0.017 ns |
| 由 WNS 折算 Fmax | 32.187 MHz | 32.227 MHz | +0.039 MHz |

两臂均满足 30.303 MHz 建立和保持约束。候选的 4,608 bit 数据阵列没有推断成分布式 RAM，LUT as Distributed RAM 仍为 88，与基线相同；FF 增量几乎等于数据阵列容量。板卡预设自带 4 条 PS DDR 负 skew critical warning，两臂相同，不是本缓冲引入。

按相同 30.303 MHz 约束折算，整图从 1,204.63 us 降到 1,147.61 us，少 57.02 us。按各自 WNS 折算 Fmax，整图从 1,134.11 us 降到 1,079.10 us，少 55.01 us，仍有约 5.10% 时间收益。但当前面积和保持余量代价不相称，决定暂缓，详见 decision.json（decision.json）。

## 文件

| 文件 | 内容 |
|---|---|
| summary.json（summary.json） | 结论、周期、正确性、资源和时间折算 |
| results.csv（results.csv） | 关键指标表 |
| scores.csv（scores.csv） | 十个整数分数逐项对照 |
| weight_event_comparison.csv（weight_event_comparison.csv） | 576 次权重访问的周期、停等和命中 |
| sim/comparison.json（sim/comparison.json） | Icarus 两臂完整结果 |
| logs_read_reuse.txt（logs_read_reuse.txt） | 读取复用分析原始输出 |
| logs_wbuf36_epv_test.txt（logs_wbuf36_epv_test.txt） | EPV 定向测试原始输出 |
| logs_autotile_tests.txt（logs_autotile_tests.txt） | 正式 AutoTile 40 项回归 |
| prepare_research.py（prepare_research.py） | 生成独立 RTL/codegen 副本 |
| run_weight_buffer.py（run_weight_buffer.py） | 同输入 Icarus A/B、逐层转储和结果表 |
| run_vivado.py（run_vivado.py） | 同约束 Vivado A/B |
| make_report.py（make_report.py） | 汇总 CSV、JSON 和第二目录副本 |
| verify_artifacts.py（verify_artifacts.py） | 核对周期、分数、事件、源码边界和回归日志 |
| run_all.ps1（run_all.ps1） | 一键复跑入口；重复综合加 `-ForceVivado` |

## 复跑命令

在仓库根目录执行。基线固件目录须已存在；Vivado 临时构建放 `E:/codexproject`。

```powershell
python -X utf8 -B 03_开发复现/分析第二层读取复用.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/prepare_research.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/run_weight_buffer.py --src E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --out 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/sim
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/run_vivado.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/make_report.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day11_conv2_weight_buffer/verify_artifacts.py
```

重复运行 Vivado 且保留同一临时目录名时加 `--force`；脚本只删除本任务在 `E:/codexproject/day11_wbuf36_vivado_*` 下验证过的目录。也可用 `run_all.ps1 -ForceVivado` 一次执行全部步骤。

## 剩余成本

- 本任务没有 PYNQ-Z2 实板测量，不能把 Icarus 的 1,728 周期直接称为板端收益。
- 当前决定暂缓。若要重新评估，先强制或改写为真正的分布式 RAM/BRAM，消除 4,608 bit 数据 FF，再重跑同约束 Vivado。
- 只有资源可接受且 WNS/WHS 不劣于基线后，才值得生成候选位流，重跑 23,645 张和 333 个固定输入，并核对替换固件与运行时重载权重的板端行为。
- 正式 RTL、工具、软件和固件不需要改动。
