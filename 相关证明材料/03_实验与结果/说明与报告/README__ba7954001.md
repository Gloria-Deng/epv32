# `03_实验与结果/results/` —— 证据底座，以及「哪份是真源」

官方 4.1.5 一.3 要求「数据尽可能以图表或表格形式呈现，图表需标注数据来源」，
本目录就是那些来源的落盘处：**测量结论里每一个数都指向这里的一份归档**，
判定读的是归档字段而不是命令退出码（为什么不许看退出码，见下文 `_probe_subset` 说明）。

## 一、归档来源

项目 RTL 位于 `../01_设计源码/rtl/`。仿真、综合及实板测量分别保留自己的产物。

## 二、目录性质速查

| 子目录 | 是什么 | 谁写的 |
|---|---|---|
| `compliance/` | 官方 riscv-tests 三套件逐用例判决 | `../02_验证与工具/flow/rt.py` |
| `isco/` | 黄金模型 ↔ RTL 逐条退休轨迹双向比对（连两侧源码哈希一起记） | `../02_验证与工具/flow/iss_compare.py` |
| `iss/` | 黄金模型自检断言读数 | `../02_验证与工具/tb/golden/epv_iss.py` |
| `bench/` | 加速比、访存敏感性、CIFAR-10 在环 | `../02_验证与工具/flow/rt.py` |
| `synth/` | Yosys 通用单元统计 | `../02_验证与工具/tools/synth_archive.py` |
| `bench/board/` | PYNQ-Z2 实板输出 | `../02_验证与工具/flow/pynq_z2/README.md` |
| `lint/` `trace/` `wave/` | Verilator lint、退休轨迹、波形 | `../02_验证与工具/flow/lint_rtl.sh`、`../02_验证与工具/tb/sim_main.cpp` |
| `logs/` | 每一步的原始 stdout（**未认证的运行也留**，按 UTC 时刻命名） | `../02_验证与工具/flow/run_all.py` |
| `matrix.json` | 各步运行结果及汇总 | `../02_验证与工具/flow/run_all.py` |
| `_probe_subset_NOT_A_VERDICT.json` | **只跑子集的探针产物，不是交付结论**（旧名与 `matrix.json` 只差一个词，2026-09-27 改名） | `../02_验证与工具/flow/run_all.py <步名>`（按步名过滤；本脚本没有 `--only` 这个开关，未知开关会被直接拒绝） |

`_probe_subset_NOT_A_VERDICT` 那一份为什么单独警示：它由「只跑几步」的调用写出，未跑的步在文件里
呈现为 SKIP，汇总行 `all_green` 必然为 False。把它当结论读会得出「矩阵崩了」，
而真正的结论只在 `matrix.json`。

## 三、历史脚本的路径写法

`bench/` 下按研发日期命名的实验脚本保留当时工作区的目录写法。当前目录与之对应：01_项目源库_整合版即本工程根目录，03_开发复现对应 03_实验与结果/experiments/（当前复现输入在 04_数据与参考/data/当前复现输入），04_本机运行/PYNQ-Z2 对应 03_实验与结果/experiments/PYNQ-Z2，05_CIE高校_复现数据对应 04_数据与参考/data/整理输入 与 04_数据与参考/data/完整数据。完整映射见工程根 README（../../README.md） 的“历史脚本的路径映射”，data/恢复复现数据.py 已内置这套换算。
