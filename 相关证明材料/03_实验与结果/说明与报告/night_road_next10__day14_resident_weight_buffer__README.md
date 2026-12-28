# 第14天：常驻第二层权重缓冲集成

## 结论

候选已完成固件布局修复、常驻与独立入口仿真、三个范围明确的位流和 48 次实板推理，全部检查通过。候选 RTL 已接入生产 `rtl`，正式发布由 root 按 summary.json（summary.json） 的建议目录执行。current12 常驻第二层从 19,135 降到 17,407 周期，整图从 36,514 降到 34,786 周期；current12 独立第二层从 19,123 降到 17,395 周期，整图从 36,504 降到 34,776 周期。两组均为 432 次命中、144 次未命中。

current10 常驻第二层从 10,577 降到 10,001 周期，整图从 21,879 降到 21,303 周期，144 次命中、144 次未命中。current10 独立权重首址为 0x80006680，576 次读取均不满足低四位 C，因此保留无缓存正式位流，不声称周期收益。

最终采用决定以 summary.json（summary.json） 为准。全部功能、布局布线和板端检查通过前，不发布正式位流。

## 固件布局修复

旧常驻构建把两套生成代码都命名为 `at_cifar10_int8_*`，ELF 中同时保留两套同名静态符号和局部函数，存在链接布局风险。旧第二层权重首址为 0x800046D4，0/576 次读取满足低四位 C。板端用 current12 样本实测旧常驻 image10 的分数和周期与独立一致，没有复现 8×8 错入口，因此不把它写成已发生的功能错误。

build_resident.py（../../../../../02_验证与工具/flow/pynq_z2/build_resident.py） 为每套图像生成独立副本并重命名符号，把 2,304 B 第二层权重放入专门的只读段。epv32_resident.ld（../../../../../01_设计源码/sw/mem/epv32_resident.ld） 显式选择 `image8.o` 和 `image10.o` 的权重段，16 B 对齐后保留 12 B 前缀，并用链接断言检查首址低四位和段大小。这 12 B 是地址布局规则，不是无说明的填充。

| 固件 | 权重符号 | 首址 | 低四位 C 读取 |
|---|---|---:|---:|
| current12 独立 image10 | `at_cifar10_int8_w_conv2` | 0x800075EC | 576/576 |
| current12 常驻 image10 | `epv32_image10_cifar10_int8_w_conv2` | 0x80002F3C | 576/576 |
| current12 常驻 image8 | `epv32_image8_cifar10_int8_w_conv2` | 0x8000384C | 576/576 |
| current10 独立 image10 | `at_cifar10_int8_w_conv2` | 0x80006680 | 0/576 |
| current10 常驻 image10 | `epv32_image10_cifar10_int8_w_conv2` | 0x80002BAC | 576/576 |
| current10 常驻 image8 | `epv32_image8_cifar10_int8_w_conv2` | 0x800034BC | 576/576 |

current12 常驻镜像 23,980 B，可用栈 17,540 B；current10 常驻镜像 23,068 B，可用栈 19,476 B。原始布局输出在 logs（logs/） 和两个 `layout_verification*.json`。

## 缓存范围与位流拆分

候选 RTL 只对参数明确列出的只读权重范围发起缓存请求，填充也受同一范围限制。范围外读取不改变命中、未命中、填充和组计数。epv32_wbuf36.v（../../../../../01_设计源码/rtl/epv32_wbuf36.v） 与第12天分布式 RAM 候选逐字节一致，本任务改变的是范围限制、接线和固件布局。

不能把 current12 独立范围与常驻范围放进同一位流。常驻固件在 0x800075EC 附近放栈和临时数据，KWS 会从该地址读取；同址缓存会产生 162 次假命中并改变 648 周期，存在正确性风险。因此最终拆为：

- `resident`：current12 常驻 image10、image8 两段，入口使用 `prefer_resident=True`。
- `independent`：current12 独立 image10 一段，入口使用 `prefer_resident=False`。
- `current10_resident`：current10 常驻 image10、image8 两段，入口使用 `prefer_resident=True`。

current10 独立继续使用无缓存正式 RTL。current12 常驻 image8 的读取顺序为 0x8000384C、0x80003A8C、0x8000388C、0x80003ACC……，相邻请求跨越多个 36 项组，实际 0 次命中，周期不变。该项只报告实测结果，不强求收益。

## 仿真结果

同一输入、同一固件的正式与候选 RTL 对照覆盖可写图像、可写关键词、重载读取、正常常驻 8×8 入口、镜像触发和不触发、10×10、图像与关键词切换。最终十分数和逐层周期均纳入比较，额外结果读取包含 0x244，即第 8 个额外字。

| 入口 | conv2 正式/候选 | 整图正式/候选 | 命中/未命中 |
|---|---:|---:|---:|
| current12 常驻 image10 | 19,135 / 17,407 | 36,514 / 34,786 | 432 / 144 |
| current12 独立 image10 | 19,123 / 17,395 | 36,504 / 34,776 | 432 / 144 |
| current10 常驻 image10 | 10,577 / 10,001 | 21,879 / 21,303 | 144 / 144 |

current12 的 `image10` 入口实际接收 12×12 紧凑 RGB 输入，current10 的 `image10` 入口接收 10×10 输入。current12 参考十分数为 `23, 53, -26, -53, -52, -71, -72, -56, 33, 37`；current10 为 `54, 48, -33, -38, -46, -57, -63, -54, 38, 5`。机器可读结果在 simulation.json（simulation.json） 和 simulation_current10.json（simulation_current10.json），逐用例原始 CSV 在 sim（sim/），日志在 logs/simulation.txt（logs/simulation.txt） 与 logs/simulation_current10.txt（logs/simulation_current10.txt）。

候选 RTL 的 20 条 EPV 编码一致性已通过：默认与 VREQ4.RELU 生产臂合计 20/20，寄存器、存储、EPV、陷入和总线检查均一致。原始输出在 logs/encoding.txt（logs/encoding.txt），汇总在 encoding_summary.json（encoding_summary.json）。

## 布局布线

三个位流均使用 `xc7z020clg400-1`、shared 设计、30.303 MHz 请求时钟和原 33.000 ns 约束。

| 位流 | Slice LUT | Slice FF | LUTRAM | BRAM | WNS | WHS | 由 WNS 折算 Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| current12 常驻 | 14,787 | 5,702 | 260 | 13 | +1.366 ns | +0.027 ns | 31.612 MHz |
| current12 独立 | 14,806 | 5,705 | 260 | 13 | +1.068 ns | +0.021 ns | 31.317 MHz |
| current10 常驻 | 14,801 | 5,702 | 260 | 13 | +1.627 ns | +0.075 ns | 31.875 MHz |

作为对照，同约束 current12 正式常驻位流为 14,260 LUT、5,626 FF、88 LUTRAM、13 BRAM，WNS +1.800 ns、WHS +0.027 ns。候选增加 527 LUT、76 FF 和 172 个 LUTRAM，BRAM 不增加。原始报告在 `vivado/<target>/`，机器可读结果在 `build_<target>.json`。无范围限制的旧候选已归档到 vivado/invalid_unrestricted（vivado/invalid_unrestricted/），旧位流已删除，不得发布。

## 板端验证

本机 192.168.2.99:22 已实测 TCP 可达，SSH 登录和命令执行成功。最终一轮完成 48 次推理，0 错误；同一板卡、同一 30.303 MHz 时钟下重复得到：

| 入口 | 正式 conv2 / 整图 | 候选 conv2 / 整图 | 收益 |
|---|---:|---:|---:|
| current12 常驻 | 19,135 / 36,514 | 17,407 / 34,786 | 1,728 周期 |
| current12 独立 | 19,123 / 36,504 | 17,395 / 34,776 | 1,728 周期 |
| current10 常驻 | 10,577 / 21,879 | 10,001 / 21,303 | 576 周期 |

四档模式、正常 8×8 常驻入口、12×12 与 10×10 输入、可写图像和关键词、镜像触发和不触发、位流重载、图像与关键词切换均通过。旧常驻 current12 样本的分数和周期与独立一致，没有复现 8×8 错入口。板端结果、错误和原始回执在 `board_runs.csv`、`board_run_summary.json`、`board_errors.json` 与 `raw_receipts.jsonl`，最终检查见 summary.json（summary.json）。

## 复跑

在工程根目录执行：

```powershell
.\results\bench\night_road_next10\day14_resident_weight_buffer\run_all.ps1
```

只重建固件、仿真、lint 和报告，不重跑 Vivado、不连接板卡：

```powershell
.\results\bench\night_road_next10\day14_resident_weight_buffer\run_all.ps1 -SkipVivado -SkipBoard
```

分步命令：

```powershell
python -X utf8 -B 02_验证与工具/flow/pynq_z2/build_resident.py E:/codexproject/epv32_enhanced_rebuild_20261207/current12 --gcc-bin E:/msys64/ucrt64/bin --image10-balanced-margin 10
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/verify_layout.py --work E:/codexproject/epv32_enhanced_rebuild_20261207/current12 --toolchain E:/msys64/ucrt64/bin
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/run_resident_sim.py --source E:/codexproject/epv32_enhanced_rebuild_20261207/current12/shared --work-root E:/codexproject/day14_resident_weight_buffer/sim
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/run_current10_sim.py --source E:/codexproject/day14_current10/shared --work-root E:/codexproject/day14_resident_weight_buffer/sim_current10
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/lint_candidate.py --tag candidate
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/build_candidate.py --target all --force
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/run_board_validation.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/make_report.py
```

`build.py` 增加 `--weight-buffer resident|independent|none`。构建器在生成的 `src/epv32_pynq_top.v` 中写入对应范围常量，并在该模式启用 `EPV_WBUF36_ENABLE`；`none` 保持旧行为。独立与常驻不得混用同一范围配置。

## 生产接入与发布

全部检查通过后，integrate_production.py（integrate_production.py） 已将 `01_设计源码/rtl/epv32_core.v`、`01_设计源码/rtl/epv32_epv.v`、`01_设计源码/rtl/board/epv32_pynq_top.v` 和新增的 `01_设计源码/rtl/epv32_wbuf36.v` 接入生产 RTL。接入前后哈希在 production_integration.json（production_integration.json），生产 RTL 的单独 lint 已通过。随后用 `02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WeightBuffer resident` 重建成功，生成的 `src/epv32_defs.vh` 已启用 `EPV_WBUF36_ENABLE`，`src/epv32_wbuf36.v` 已纳入构建。

本任务没有写正式发布目录。root 可发布：

- `03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz`：current12 常驻，`prefer_resident=True`。
- `03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz`：current12 独立，`prefer_resident=False`。
- `03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz`：current10 常驻，`prefer_resident=True`。

三个目录分别使用 `bitstream/resident`、`bitstream/independent`、`bitstream/current10_resident` 的位流。完整待发布目录已归档到 overlays/resident（overlays/resident/）、overlays/independent（overlays/independent/）、overlays/current10_resident（overlays/current10_resident/），包含位流、说明文件和对应固件。current10 目录带 current10 的 `resident.bin`，不能沿用 current12 固件。

## 文件

| 文件 | 内容 |
|---|---|
| rtl（rtl） | 候选 RTL 完整副本 |
| build_candidate.py（build_candidate.py） | 三个范围明确位流的生成与暂存 |
| run_resident_sim.py（run_resident_sim.py） | current12 常驻与独立全项仿真 |
| run_current10_sim.py（run_current10_sim.py） | current10 常驻对照 |
| run_board_validation.py（run_board_validation.py） | 板端功能、重载与切换检查 |
| verify_layout.py（verify_layout.py） | 符号、权重字节、地址和旧合并问题核对 |
| old_resident.bin（old_resident.bin） | 第 12 天包内 23,940 B 旧常驻固件，用于保留旧地址和板端行为对照 |
| lint_candidate.py（lint_candidate.py） | 新模块与完整顶层 lint |
| verify_encoding.py（verify_encoding.py） | 20 条 EPV 编码一致性 |
| prepare_encoding_rtl.py（prepare_encoding_rtl.py） | 生成完整候选 RTL 树供编码检查 |
| make_report.py（make_report.py） | 汇总采用检查与建议目录 |
| integrate_production.py（integrate_production.py） | 全部通过后复制候选 RTL 到生产 rtl，不发布位流 |
