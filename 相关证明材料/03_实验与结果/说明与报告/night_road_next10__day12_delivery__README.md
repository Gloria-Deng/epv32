# 第 12 天研发交付

本目录提供新研发包的关包回执、干净位置重建、道路评估和核对程序。正式包与生产 RTL、正式固件保持不变。

## 三条复制命令

在解压后的工程根目录执行。Windows 使用 PowerShell 7，Python 3.11，固件构建需要本机 RISC-V GCC；芯片实现另需 Vivado 2026.1。

### 1. 四档固件重建与 AutoTile

```powershell
./03_实验与结果/results/bench/night_road_next10/day12_delivery/rebuild_package.ps1 `
  -Archive D:/交付/端侧神经网络加速芯片_高校赛道_第12天研发包_20261207.zip `
  -Unpack E:/codexproject/day12_clean_unpack `
  -Rebuild E:/codexproject/day12_clean_rebuild `
  -Verification E:/codexproject/day12_clean_rebuild/package_verification.json
```

该命令要求解压目录和重建目录尚不存在。四档各重建图像、十分类、常驻、关键词和连续关键词五个程序，共 20 项，并运行原有 40 项 AutoTile 检查。

### 2. 道路四组合评估

```powershell
./03_实验与结果/results/bench/night_road_next10/day12_delivery/run_road_evaluation.ps1 `
  -DataRoot E:/data/day12 -MioTar E:/data/day12/mio-official.tar `
  -Out E:/codexproject/day12_road_results -WorkDir E:/codexproject/day12_road_work
```

原始数据相对位置见 道路入口说明（../day12_road_entry/README.md）。所有结果写到 `-Out`，不改动解压目录。

### 3. 芯片整图仿真

```powershell
./03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer/run_all.ps1 `
  -FirmwareSrc E:/codexproject/day12_clean_rebuild/current12/image10/src `
  -Work E:/codexproject/day12_chip_verify
```

该命令用同一固件和输入比较正式实现、第 11 天 FF 原型和第 12 天分布式 RAM 候选。需要 Vivado 的完整综合与布局布线另加 `-ForceVivado`。

## 打包与回执

在源工程根目录执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_delivery/package_day12.py `
  D:/交付/端侧神经网络加速芯片_高校赛道_第12天研发包_20261207.zip
```

打包程序先写包内 `package_inputs.json`，关包并检查 CRC 后，再写包外 `.receipt.json`。回执记录实际文件名、最终字节数、成员数、整包 SHA-256 和生成时间。复核程序必须用 `--out` 指定结果位置，不覆盖包内文件。

## 核对内容

- 包内每个成员与当前源目录、干净解压目录逐字节比较。
- 包内输入清单逐文件 SHA-256 核对。
- 包外回执与最终压缩包的文件名、大小、校验值和成员数核对。
- 修正定位器、开发集参考结果、道路决定代码和三项复跑入口必须存在。
- 四档 20 项重建程序与包内固件逐字节比较。
- AutoTile 原有 40 项检查全部通过。

打包前运行 `python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_delivery/verify_experiments.py`，可一次核对道路、芯片、指令、分类诊断、独立数据清单和三种真实样例，结果写入 `experiment_verification.json`。

最终数字见包外验收报告；本目录的 `DECISIONS.md` 记录各候选的采用决定。
