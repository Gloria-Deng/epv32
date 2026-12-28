# 第 12 天：生产配置执行 VREQ4.RELU 并与黄金 ISS 逐次比较

## 结论

默认通用仿真复跑保持原成绩：7 个可比程序的 R、S、E、T、B 五类投影全部一致，完整结束 7/7，EPV 指令覆盖 19/20，唯一未执行项仍为 VREQ4.RELU。

新增可选生产配置后，同一份 37,100 B 生产固件同时交给 RTL 和黄金 ISS。RTL 使用 `+define+EPV_ENABLE_VREQ4_RELU` 编译，ISS 使用 `requant_relu_enable=True`。生产程序完整结束，VREQ4.RELU 动态执行 256 次，RTL 与 ISS 的 256 次向量写回逐项相同，最终十类分数和完整 UART 输出相同。默认 19 条与生产新增 1 条合并后，20 条 EPV 指令均有实际执行记录，合并覆盖率 20/20。

本次没有修改公共 `02_验证与工具/flow/iss_compare_epv.py`、`02_验证与工具/tb/epv32_trace_top.v`、RTL、ISS 或生产固件。可选配置由本目录运行器实现，编译和仿真中间件全部放在 `E:/codexproject/day12_vreq4_work`。

## 比较方法

- 默认臂直接调用公共 `02_验证与工具/flow/iss_compare_epv.py` 的原始比较逻辑，只把工程副本和输出目录重定向到临时工作区，公共归档不写入。任务描述的 `03_实验与结果/results/bench/isco_probe/epv.json` 在工程中不存在；实际公共归档为 `03_实验与结果/results/isco_probe/epv.json`，本次逐行结果与该归档一致。
- 生产臂使用当前 12×12、20 VRF、首层 5×3、第二层 4×4 bias 复用固件。固件为 `03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/candidate_firmware.bin`，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`。
- RTL 和 ISS 装载同一个扁平固件镜像。输入为固件内置 CIFAR 样本 0，因此不存在两边输入不同或主机额外注入的问题。
- 逐项比较公共比对器的五个投影：通用寄存器写回 R、标量 store S、EPV 退休及 128 位向量写回 E、精确陷入 T、SVB 四拍总线写 B。
- VREQ4.RELU 的实际执行次数由 E 记录回指指令字现场解码，判据为 CUSTOM1 且 funct7=14，不按程序名或静态代码行数推断。
- 最终输出同时核对最后一条 `LOGITS=` 的十个 int8 分数和完整 UART 字节流。

## 结果

| 配置 | 可比程序 | R | S | E | T | B | 完整结束 | EPV 覆盖 | 总判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 默认通用仿真 | 7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 19/20 | 通过 |
| 生产 VREQ4.RELU | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 生产臂新增 VREQ4.RELU | 通过 |
| 合并 | 8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 20/20 | 通过 |

生产臂的 VREQ4.RELU 记录：

| 项目 | RTL | ISS | 结果 |
|---|---:|---:|---|
| 动态执行次数 | 256 | 256 | 相同 |
| 每次 128 位向量写回 | 256 条 | 256 条 | 逐条相同 |
| 最终十类分数 | 见下 | 见下 | 相同 |
| 完整 UART | 见原始 JSON | 见原始 JSON | 逐字节相同 |

生产程序 RTL 与 ISS 各退休 10,473,195 条指令，各产生 68,726 条 E 记录和 2,736 条 SVB 总线写记录，陷入均为 0。RTL 在 12,335,382 周期以 `COMMIT=0` 正常结束，ISS 同步停止。

最终十类分数：`-36, -42, 10, -20, 23, -6, -6, 3, -58, -55`。

全部 256 条写回的 PC、向量号、四个 32 位片段和 vcfg 见 vreq4_relu_records.csv（vreq4_relu_records.csv）。20 条指令的默认动态次数、生产动态次数、合并次数及首次记录位置见 coverage.csv（coverage.csv）。

## 复跑

从解压后的工程根目录运行。使用项目现有的 Python、Verilator、RISC-V GCC 和 MSYS2。将压缩包解压到英文短路径，并把 `-Work` 指向新的英文短路径，供 MSYS2 的 `make` 读写编译文件。第一次运行会调用 `02_验证与工具/flow/build_sim.sh` 生成通用仿真器，再编译启用 `VREQ4.RELU` 的生产仿真器。

```powershell
$isa = '03_实验与结果/results/bench/night_road_next10/day12_vreq4_relu'
$work = Join-Path 'E:/codexproject' ('rv_isa_' + [guid]::NewGuid().ToString('N'))
& "./$isa/run_all.ps1" -Work $work
python -X utf8 -B "$isa/verify_artifacts.py"
```

可以单独运行通用或生产配置。通用模式在需要时编译 `build/sim/epv32sim.exe`。每次运行会在终端列出模式和本次覆盖率，并在 结果摘要（summary.json） 的 `run` 下记录本次执行的配置。完整模式实际运行通用和生产两个配置，各覆盖 19/20，合计 20/20。

仅通用模式把本次 19/20 指向 `default_epv.json`，原有合计及其生成记录保留。仅生产模式会报告本次 19/20 和 256 次 `VREQ4.RELU`。如有合计，终端与 `combined_run` 会列出两份输入的文件名和来源。`packaged_archive` 表示随包存档，`previous_run` 表示同目录曾运行过的结果，`current_run` 表示本次结果。

```powershell
python -X utf8 -B "$isa/run_vreq4_relu.py" --mode default --work $work
python -X utf8 -B "$isa/run_vreq4_relu.py" --mode production --work $work
python -X utf8 -B "$isa/verify_artifacts.py"
```

专项摘要、逐条写回和覆盖表写到 `$isa` 目录。首次编译通用仿真器的输出在 `$work/build_default_sim.txt`，生产仿真器与临时工作文件在 `$work`。

产物检查按顺序核对 256 次写回的执行序号、指令位置、目的寄存器、完整 128 位写回及向量配置。指令计数表的通用、生产和合计列逐条与执行结果核对。出现差异时，程序给出第一处错值的位置、列名、期望值和实际值，并返回非零。

生产固件包含多个历史对照模式，完整运行需要 20,000,000 周期窗口。首轮 8,000,000 周期在标量对照模式超时，未把超时结果计为通过；原始记录保存在 `production_epv_timeout_8m.json` 和 `logs_production_timeout_8m.txt`。最终运行完整结束。

## 文件

| 文件 | 内容 |
|---|---|
| run_vreq4_relu.py（run_vreq4_relu.py） | 默认复跑、生产仿真器构建、生产逐指令比较和汇总 |
| run_all.ps1（run_all.ps1） | 一键复跑入口 |
| verify_artifacts.py（verify_artifacts.py） | 回读 JSON、CSV、固件哈希和默认归档一致性 |
| default_epv.json（default_epv.json） | 默认 8 程序完整结果，19/20 |
| production_epv.json（production_epv.json） | 生产配置逐指令比较、256 条 VREQ4.RELU 写回和最终输出 |
| production_rtl_result.json（production_rtl_result.json） | 生产 RTL 仿真的原始结果 JSON |
| summary.json（summary.json） | 通用、生产、合计摘要及本次运行和合计来源 |
| results.csv（results.csv） | 三组五投影与覆盖率表 |
| coverage.csv（coverage.csv） | 20 条指令的实际执行记录汇总 |
| vreq4_relu_records.csv（vreq4_relu_records.csv） | 256 次 VREQ4.RELU 的逐次向量写回 |
| logs_all.txt（logs_all.txt） | 最终一键复跑原始输出 |
| logs_verify.txt（logs_verify.txt） | 23 项产物核对结果 |
| logs_default.txt（logs_default.txt） | 默认复跑原始输出 |
| logs_build_production_sim.txt（logs_build_production_sim.txt） | 生产仿真器编译命令与原始输出 |
| logs_production.txt（logs_production.txt） | 生产比较运行输出 |
| logs_production_vreq4_relu.txt（logs_production_vreq4_relu.txt） | 256 条 RTL/ISS 原始 E 记录对照 |

## 边界

- 本次是生产配置的 RTL 仿真与黄金 ISS 比较，没有新增 PYNQ-Z2 实板测量。
- 默认臂仍保留公共归档的两项既有边界：`nn_cifar` 因整网窗口过大未纳入；`epv_mem_traps` 只按 RTL 精确陷入契约判定，不参与可比程序分母。
- 复跑需要本机现有 RISC-V 工具链、Verilator、`E:/msys64/ucrt64/bin` 和 `E:/msys64/usr/bin`。运行器已把 `make` 所在目录加入 PATH，临时目录使用 ASCII 路径，避免 Windows 下 Unicode 路径进入 make 依赖。
