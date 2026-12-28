# 02_验证与工具/流程脚本/ 说明

本目录是「一条命令跑齐全套工程证据」的那条链：`run_all.py` 是矩阵本体，每步既跑命令也断言归档里的字段，命令退 0 而没产出预期字段就判红。其余是它逐步调用的门禁与归档写入者，跑完把读数落进 `03_实验与结果/results/`。

答辩 PPT、设计报告、演示视频等交付材料已移到工作区根目录的同级文件夹，本链只跑工程校验：RTL lint、仿真构建、ISS 自检、EPV 基准与自检、神经网络基准、CIFAR-10 在环、访存敏感性、RISC-V 合规套件、随机轨迹、综合、编码一致性，以及归档同源核对、轨迹收成、表格形状三道后置格。步序不是摆设：好几步读的是前一步刚落盘的那份归档，例如 `isco_trace` 读 `03_实验与结果/results/compliance/*.json` 当分母。

运行：在工程根目录执行 `python 02_验证与工具/流程脚本/run_all.py`，全部 21 步绿即工程自校验通过；只跑某一步用 `python 02_验证与工具/流程脚本/run_all.py <步名>`。

| # | 步骤 | 它产出什么 | 证据文件 |
|---:|---|---|---|
| 1 | `lint` | 调 `lint_rtl.sh`，Verilator lint | `03_实验与结果/results/lint` |
| 2 | `build_sim` | 调 `build_sim.sh`，构建仿真器 | `03_实验与结果/results/sim` |
| 3 | `iss_selftest` | 调 `epv_iss.py`，黄金 ISS 自检 | `03_实验与结果/结构化记录/iss__selftest.json` |
| 4 | `epv_bisect` | 调 `rt.py`，EPV 二分基准 | `03_实验与结果/结构化记录/sim__epv_bisect.json` |
| 5 | `epv_selftest` | 调 `rt.py`，EPV 自检 | `03_实验与结果/结构化记录/sim__epv_selftest.json` |
| 6 | `epv_profile` | 调 `rt.py`，EPV 逐层剖析 | `03_实验与结果/results/sim` |
| 7 | `nn_bench` | 调 `rt.py`、`bench_archive.py`，神经网络基准 | `03_实验与结果/results/bench` |
| 8 | `nn_net` | 调 `net_archive.py`、`rt.py`，网络在环 | `03_实验与结果/results/bench` |
| 9 | `cifar10_net` | 调 `cifar_archive.py`、`rt.py`，CIFAR-10 在环 | `03_实验与结果/结构化记录/cifar10_int8.json` |
| 10 | `mem_sensitivity` | 调 `mem_sensitivity.py`，访存敏感性 | `03_实验与结果/结构化记录/mem_sensitivity.json` |
| 11 | `rv32ui` | 调 `rt.py`，RV32UI 合规 | `03_实验与结果/结构化记录/compliance__rv32ui.json` |
| 12 | `rv32um` | 调 `rt.py`，RV32UM 合规 | `03_实验与结果/结构化记录/compliance__rv32um.json` |
| 13 | `rv32mi` | 调 `rt.py`，RV32MI 合规 | `03_实验与结果/结构化记录/compliance__rv32mi.json` |
| 14 | `micro_bisect` | 调 `rt.py`，微基准二分 | `03_实验与结果/results/sim` |
| 15 | `isco_trace` | 调 `epv_iss.py`、`iss_compare.py`，指令级协同仿真 | `03_实验与结果/results/isco_probe` |
| 16 | `rand_trace` | 调 `rand_trace.py`，随机退休轨迹 | `03_实验与结果/results/rand_trace` |
| 17 | `synthesis` | 调 `synth_archive.py`，Yosys 综合 | `03_实验与结果/results/synth` |
| 18 | `encoding_gate` | 调 `check_encoding_consistency.py`，编码一致性 | 判决行 |
| 19 | `archive_clobber`（后置） | 调 `check_archive_clobber.py`，归档与矩阵同源核对 | 判决行 |
| 20 | `compact_traces`（后置） | 调 `compact_traces.py`，轨迹收成压缩件 | `03_实验与结果/results/traces` |
| 21 | `table_shape`（后置） | 调 `check_table_shape.py`，Markdown 表格形状 | 判决行 |

辅助脚本：`rt.py` 是仿真运行器，`iss_compare.py` / `iss_compare_epv.py` 做指令级比对，`compress_artifact.py` 把大于 10 MB 的明文波形收成 `.vcd.gz` 并留收条，`toolchain_env.py` 定位 RISC-V 工具链与 Verilator，`pynq_results.py` 汇总 PYNQ-Z2 实板读数。`build_sim.sh` / `build_sim_noepv.sh` / `lint_rtl.sh` 是构建与 lint 入口，`synth_*.ys` 是综合脚本。

历史脚本里出现的旧工作区路径（01_项目源库_整合版、03_开发复现、04_本机运行、05_CIE高校）与网盘 G:/、旧本地 E:/codexproject 路径，靠工程根 README 的历史映射表与 `04_数据与参考/数据恢复工具/data__恢复复现数据.py` 的翻译表对应到当前结构，不改写历史脚本本身。