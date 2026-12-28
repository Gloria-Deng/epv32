# 第 12 天：36 项卷积权重缓冲的分布式 RAM 实现

## 结论

同固件、同输入 Icarus 整图对照已经通过：第二层 17,395 周期，整图 34,776 周期，权重命中 432 次、未命中 144 次。第一层 13,123 周期，pool+FC 3,847 周期。两层输出和十个整数分类分数与正式实现逐项相同。

Vivado 2026.1 模块综合已确认 36×128 bit 数据阵列推断为分布式 RAM，不再落成数据 FF。整片 30.303 MHz 布局布线满足 33.000 ns 建立和保持约束。建议采纳第 12 天候选进入正式集成与板端验证；第 11 天 FF 原型淘汰，正式实现继续保留。当前没有修改生产 RTL，也没有上板，正式替换位流前需确认板端行为。

## 实现变化

研发副本只修改 research_rtl/epv32_wbuf36.v（research_rtl/epv32_wbuf36.v），完整差异见 wbuf36.diff（wbuf36.diff）。

- 数据阵列使用独立的 `always @(posedge clk)` 写进程，只有 `enable && fill` 时写入。
- 数据读保持异步读，地址仍为组内减组起址后的 16 B 索引。
- 异步复位、36 位有效位、组起址、组有效位和统计计数器放在另一个 `always @(posedge clk or negedge rst_n)` 进程。
- 数据条目不复位，未有效条目不会被读取。有效位复位覆盖替换固件后重新启动。
- EPV 接线、固件、输入和正式 4×4 计算次序均与第 11 天相同。第 11 天副本中的其余 RTL 逐字节复制，生产 RTL 未修改。

模块综合原始报告在 reports/module_synth/（reports/module_synth/）。最终映射为 `entries_reg -> RAM64M x 43`，展开为 172 个 `RAMD64E`；模块共 229 个 FF、0 个 BRAM。

## 同输入 Icarus 整图仿真

输入为 `image12.mem`，SHA-256 `a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a`。两臂使用同一份 37,100 B 固件，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`。

| 指标 | 正式实现 | 第 11 天原型 | 第 12 天候选 |
|---|---:|---:|---:|
| conv1 周期 | 13,123 | 13,123 | 13,123 |
| 第二层周期 | 19,123 | 17,395 | 17,395 |
| pool+FC 周期 | 3,847 | 3,847 | 3,847 |
| 整图周期 | 36,504 | 34,776 | 34,776 |
| 权重 LVB 指令 | 576 | 576 | 576 |
| 权重内存字 | 2,304 | 576 | 576 |
| 权重命中 | 0 | 432 | 432 |
| 权重未命中 | 576 | 144 | 144 |
| 填充 | 0 | 144 | 144 |
| 换组 | 0 | 4 | 4 |
| 固件字节数 | 37,100 B | 37,100 B | 37,100 B |
| 固件 conv2 栈帧 | 96 B | 96 B | 96 B |

第二层减少 1,728 周期，整图减少 1,728 周期。432 次命中每次由 6 周期降为 2 周期，144 次未命中仍为 6 周期。逐层输出 `l1a` 1,616 B、`l2a` 1,040 B 差异均为 0。十个 int16 分数为 `23, 53, -26, -53, -52, -71, -72, -56, 33, 37`。

完整机器可读结果在 sim/comparison.json（sim/comparison.json），逐事件结果在 sim/candidate/weight_lvb_events.csv（sim/candidate/weight_lvb_events.csv） 和 sim/candidate/weight_lvb_outcomes.csv（sim/candidate/weight_lvb_outcomes.csv）。定向测试覆盖复位、替换固件、SVB 失效、组间跳转和返回旧组，原始输出在 logs/wbuf36_epv_test.txt（logs/wbuf36_epv_test.txt）。

## Vivado 资源与时钟

正式实现和第 12 天候选均使用 `xc7z020clg400-1`、`cifar-adaptive`、30.303 MHz 请求时钟和原 33.000 ns 约束，并在本次重新布局布线。第 11 天列引用旧 FF 原型的同约束归档结果。

| 指标 | 正式实现 | 第 11 天原型 | 第 12 天候选 |
|---|---:|---:|---:|
| Slice LUT | 14,211 | 15,630 | 14,699 |
| Slice FF | 5,626 | 10,299 | 5,696 |
| 用作分布式 RAM 的 LUT | 88 | 88 | 260 |
| BRAM tile | 13 | 13 | 13 |
| WNS @30.303 MHz | +1.932 ns | +1.970 ns | +1.046 ns |
| WHS @30.303 MHz | +0.098 ns | +0.081 ns | +0.027 ns |
| 由 WNS 折算 Fmax | 32.187 MHz | 32.227 MHz | 31.295 MHz |
| 固件 conv2 栈帧 | 96 B | 96 B | 96 B |

第 12 天相对正式实现增加 488 LUT（3.43%）、70 FF（1.24%）和 172 个用作分布式 RAM 的 LUT，BRAM 不增加。相对第 11 天 FF 原型，LUT 减少 931，FF 减少 4,603，周期收益不变。代价是建立余量减少 0.886 ns、保持余量减少 0.071 ns；两者仍为正。模块单独综合使用 172 个 LUTRAM、229 个 FF 和 0 个 BRAM，整片 LUTRAM 增量也是 172。

原始报告在 vivado/baseline/（vivado/baseline/） 和 vivado/candidate/（vivado/candidate/），机器可读汇总在 vivado/summary.json（vivado/summary.json）。三栏完整比较表在 comparison.csv（comparison.csv）。

## 采用建议

- 正式实现：保留，不修改生产 RTL。
- 第 11 天 FF 原型：淘汰。面积代价为 1,419 LUT 和 4,673 FF，第 12 天在相同周期收益下消除了这项代价。
- 第 12 天分布式 RAM 候选：建议采纳进入正式集成与板端验证。它满足原 33 ns 约束，面积增量小，但保持余量降到 +0.027 ns，正式替换位流前应复核板端时钟和复位行为。

本轮没有尝试 4 组 36×32 bit 备选，因为数据阵列已经推断为 LUTRAM，且建立、保持均满足原约束。若后续要求余量不得低于正式基线，再单独尝试 4 组方案，每次只改存储拆分这一项。

## 复跑命令

在工程根目录执行。固件目录须已存在；Vivado 工程、缓存和中间文件放 `E:/codexproject/day12_chip_work`。

只跑 Icarus 整图对照和定向测试：

```powershell
.\results\bench\night_road_next10\day12_conv2_weight_buffer\run_all.ps1 -FirmwareSrc E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src
```

同时重跑模块综合、整片布局布线和报告核对：

```powershell
.\results\bench\night_road_next10\day12_conv2_weight_buffer\run_all.ps1 -FirmwareSrc E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src -ForceVivado
```

`FirmwareSrc` 指向命令 1 重建的 `current12/image10/src`，不依赖本机预先存在的同名目录。分步命令如下：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/run_module_synth.py --force
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/run_weight_buffer.py --src E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --out 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/sim
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/run_vivado.py --firmware E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src --force
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/make_report.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/verify_artifacts.py
```

本机 Vivado 实际路径为 `E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat`，版本为 2026.1。模块综合和整片构建均从 ASCII 临时目录启动，避免 Vivado 2026.1 在中文当前目录下读入路径时崩溃。可重新生成的 `.vvp`、`.mem`、`.hex`、逐周期 CSV 和测试台副本会移到 `E:/codexproject/day12_chip_work/sim_intermediates`。

## 文件

| 文件 | 内容 |
|---|---|
| research_rtl/epv32_wbuf36.v（research_rtl/epv32_wbuf36.v） | 第 12 天分布式 RAM 候选 |
| wbuf36.diff（wbuf36.diff） | 第 11 天到第 12 天的唯一 RTL 差异 |
| run_module_synth.py（run_module_synth.py） | 模块综合与存储类型检查 |
| run_weight_buffer.py（run_weight_buffer.py） | 同输入 Icarus A/B |
| run_vivado.py（run_vivado.py） | 同约束整片布局布线 |
| make_report.py（make_report.py） | 生成三栏比较和汇总 |
| verify_artifacts.py（verify_artifacts.py） | 核对周期、分数、存储类型、时序和源码边界 |
| run_all.ps1（run_all.ps1） | 一键复跑入口 |
| comparison.csv（comparison.csv） | 三栏完整比较表 |
| summary.json（summary.json） | 机器可读汇总 |
| verification.json（verification.json） | 自动核对结果 |

## 剩余成本

- 本任务没有 PYNQ-Z2 实板测量，Icarus 周期收益不能直接称为板端收益。
- 正式 RTL、旧原型和正式固件均保留，未修改生产文件。
