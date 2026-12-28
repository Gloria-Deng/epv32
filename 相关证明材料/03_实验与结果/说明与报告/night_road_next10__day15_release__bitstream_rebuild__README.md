# 第15天：三种位流从发布包重新构建

本目录只负责重新生成 current12 常驻、current12 独立和 current10 常驻三种位流。输入来自包内生产 `rtl`、`02_验证与工具/flow/pynq_z2/board_files`、`02_验证与工具/flow/pynq_z2` 构建脚本和三个正式发布目录，不使用旧 E 盘实验副本。

## 修复

`day14_resident_weight_buffer/build_candidate.py` 原来解析了 `--base`，但没有赋给模块全局变量 `BASE`，实际始终复制旧 E 盘目录。现在 `main()` 将 `args.base` 赋给 `BASE`，并新增 `--rtl-root`、`--board-files`，让 day15 显式指定包内生产 RTL 和板卡文件。原 `--stage-only` 行为保留；新增 `--result-root` 和 `--no-stage`，避免 day15 构建回写 day14 的固件、暂存目录和结果。

## 使用

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --check
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --prepare-only
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --target all
```

`--check` 只检查发布目录、固件、板卡文件和 Vivado，写出 `check.json`。`--prepare-only` 将全部输入复制到 `prepared/`，逐文件记录原始绝对路径、目标绝对路径、字节数和 SHA-256，写出 `prepared/copy_manifest.json`。默认源基础目录 `source_base/` 只含 `build_overlay.tcl`、`epv32_pynq.xdc`、`run_epv32.py` 和来源记录；生产 RTL 由构建器复制，不在基础目录中保留旧源码。

实际构建命令记录在 `logs/build_candidate_command.log`。Windows 下 Vivado 的 IP 文件路径超过 260 字符会失败，因此入口用 `subst` 把本目录映射到一个空闲盘符，构建命令通过如 `X:\work` 的短路径访问同一物理目录。`rebuild_summary.json` 记录使用的盘符；`verify_rebuild.py` 会还原为物理路径核对。构建器接收 `--base X:\prepared/source_base`，所以工作目录中的 `source_base.json` 和三个构建脚本可用于核对 `--base` 是否生效。每次构建先删除对应 `work/vivado_<target>`，三档顺序执行。

也可单独构建一档：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --target resident
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --target independent
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py --target current10_resident
```

默认 Vivado 为 `E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat`，本机实测版本为 2026.1。可用 `--vivado` 指定其他安装位置。若 Vivado 不存在，入口直接报错，不把准备完成写成构建完成。

## 固件来源

| 档位 | 发布目录 | 固件 |
|---|---|---|
| current12 常驻 | `03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz` | `resident.bin`，23,980 B，SHA-256 `45484de946d7dd446bd3f30f1aac90055c8a1f969883f586cd9a13aed5831c18` |
| current12 独立 | `03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz` | 同一份 current12 `resident.bin`，独立范围来自发布目录 `weight_buffer.json` 对应的 day14 布局核对 |
| current10 常驻 | `03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz` | `resident.bin`，23,068 B，SHA-256 `cc7913dca2ae60bda36c66dcf8a054e4ff1cb59c5d2ce743dbc4d558bbb02e14` |

也可以把 `--firmware` 和 `--current10` 指向 `day14_delivery/rebuild_package.ps1` 生成的 `current12`、`current10` 根目录。入口会在其下查找 `shared/resident.bin` 和 `shared/resident_weight_layout.json`，同时需要 `image10.bin` 供功能仿真使用。

## 功能仿真

准备完成后执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/run_simulation.py --tier all
```

该入口复用 day14 的 `run_resident_sim.py` 中的用例生成、编译和逐项执行函数，但将 RTL 指向生产 `rtl`，固件指向 `prepared/firmware`，结果只写本目录。current12 覆盖 17 个常驻用例和 1 个独立用例；current10 覆盖 5 个常驻用例。逐项 CSV、编译日志和仿真日志分别在 `sim_current12/`、`sim_current10/`，汇总在 `simulation_current12.json`、`simulation_current10.json`。

本次已实际执行：current12 的 18 项检查全部通过，current10 的 7 项检查全部通过。current12 常驻 conv2 为 19,135→17,407 周期，独立为 19,123→17,395 周期，均减少 1,728 周期；current10 常驻为 10,577→10,001 周期，减少 576 周期。正式与候选输出一致，命中/未命中分别为 432/144、432/144、144/144。

## 本次构建结果

Vivado 2026.1 已实际完成三档构建，`verify_rebuild.py` 的全部 25 项检查通过。三档均使用 33.000 ns 约束，时序和资源与第14天已验收结果一致：

| 位流 | WNS ns | WHS ns | LUT | FF | LUTRAM | BRAM | DSP | 新位流 SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| current12 常驻 | +1.366 | +0.027 | 14,787 | 5,702 | 260 | 13 | 20 | `9991663cb769f12f39b1857b96af593bec6f9df0aa050b57d16ed96ba6a1a752` |
| current12 独立 | +1.068 | +0.021 | 14,806 | 5,705 | 260 | 13 | 20 | `88ec68af5ee50b8fa1a67083fb28a269e8f7b68dd6f7573fa380f4ca547399a1` |
| current10 常驻 | +1.627 | +0.075 | 14,801 | 5,702 | 260 | 13 | 20 | `1acdd4fd8b122cb316eb48c1298b7b3a0823eb786975c48532f9d6596c9df90f` |

最终核对命令：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/verify_rebuild.py
```

核对包括 88 个准备文件哈希、无旧 E 盘实验输入、三档工作目录的源基础文件和生产 RTL 哈希、48 KiB 固件内存映像、位流哈希、33 ns 约束、时序和两档仿真结果。机器可读汇总为 `verification.json` 和 `resource_timing.csv`，简要表格为 `RESULTS.md`。

## 输出

- `build_<target>.json`：WNS、WHS、33 ns 约束、LUT、FF、LUTRAM、BRAM、DSP、固件和位流哈希。
- `vivado/<target>/`：Vivado 日志、布局后资源报告和布线后时序报告。
- `bitstream/<target>/`：新生成的 `.bit` 和 `.hwh`。
- `work/vivado_<target>/`：完整构建目录，含实际复制的源基础目录标记和 RTL。
- `rebuild_summary.json`：三档构建完成后生成。

本目录不改普通构建入口、评分、报告或根 README，也不改写三个正式发布目录。

## 新位流板端功能核对

三档构建完成后，用新 `.bit`/`.hwh` 配合对应发布固件，在 PYNQ-Z2 上各跑同一组 32 张图片，并逐图比较已验收发布位流的十分数、推理次数、三层周期和整图周期：

```powershell
./03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/run_validate_board.ps1
```

结果写入 `board_validation/summary.json`、`board_validation/per_image.csv` 和原始回执。临时 overlay 只用于核对，不替换正式发布目录，也不随工程包分发。
