# PYNQ-Z2 网线运行 EPV32

PYNQ Linux 从 microSD 启动。Linux 通过 AXI 让 EPV32 执行裸机固件，再读出自检、推理周期和分类分数。EPV32 的程序和模型预装在 48 KiB 片上内存里。LD0 在程序成功结束后点亮。

接好板卡后，双击 open_demo.cmd（../../demo/pynq_z2/open_demo.cmd）。8768 答辩页会显示连接状态。加载随包的 30 MHz 四区固件后，页面支持图片上传。参见四区答辩操作（../../demo/pynq_z2/README.md）。

开发板独立供电并从 microSD 启动后，电脑通过网线部署固件和执行推理，无需连接 Micro-USB。

## 第 14 天正式权重缓冲

常驻固件把 8×8 与 10×10 生成代码分开命名，第二层权重放入专用只读段。构建 shared 位流时用 `-WeightBuffer resident|independent|none` 选择缓存范围，默认 `resident`。常驻与独立范围不能混用：current12 独立权重地址与常驻栈/临时数据重合。

正式目录为 `03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz`、`image_night12_wbuf36_independent_30mhz` 和 `image10_wbuf36_resident_30mhz`。前两者使用 current12 固件，第三个使用 current10 固件。普通入口默认常驻；独立入口显式设置 `prefer_resident=False`。current10 独立权重地址不满足缓冲条件，继续使用无缓存正式位流。

```powershell
./02_验证与工具/工具脚本/build_shared_inference.ps1 -WeightBuffer resident -OutputDirectory E:/codexproject/epv32_release_build
./02_验证与工具/工具脚本/build_shared_inference.ps1 -WeightBuffer independent -OutputDirectory E:/codexproject/epv32_independent_build
```

实板周期、范围和限制见 第 14 天芯片报告（../../../03_实验与结果/说明与报告/night_road_next10__day14_resident_weight_buffer__README.md）。

## 首次连接

在另一台 Windows 电脑复现时，先安装 Python 与 Paramiko，并使用板卡实际地址连一次 SSH，在系统的 SSH 配置中保存该板卡。首次使用项目脚本时可以在本机保存登录凭据。

```powershell
python -m pip install flask paramiko numpy 'pillow>=10.0'
ssh xilinx@192.168.2.99
$localArchive = Join-Path (Get-Location).Path '../04_本机运行'
$boardDirectory = if (Test-Path -LiteralPath $localArchive -PathType Container) {
    Join-Path $localArchive '本机配置'
} else {
    Join-Path $env:LOCALAPPDATA 'EPV32-PYNQ-Z2'
}
New-Item -ItemType Directory -Path $boardDirectory -Force | Out-Null
Get-Credential -Message '输入 PYNQ-Z2 的 SSH 账号和密码' |
    Export-Clixml -LiteralPath (Join-Path $boardDirectory 'board-ssh.xml')
```

板卡地址不同可用 `-BoardAddress` 指定。单独使用板上 Python 时，只需将生成的三个文件放在同一目录。

网页启动、图片复测、关键词识别和软件回退使用同一份本机登录文件。交付包解压在竞赛工作区以外时，可给 PowerShell 命令追加 `-CredentialPath $credentialPath`，其中 `$credentialPath` 指向本机已经保存的登录文件。

## 早期内置样本版

在项目根目录用 Windows PowerShell 生成并上传早期三种实现的对照固件。

```powershell
python 02_验证与工具/板卡构建/build.py
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -Sample 3,9
& './demo/pynq_z2/start_demo.ps1' -SamplesOnly -Open
```

生成目录默认是 `../04_本机运行/PYNQ-Z2/epv32_bram`。可用 `--out`、`--board-files`、`--gcc-bin` 和 `--vivado` 指定其他位置。板卡目录为 `/home/xilinx/epv32-pynq/`，包含 `epv32_pynq.bit`、`epv32_pynq.hwh` 和 `run_epv32.py`。

独立解压后的工程自带 PYNQ-Z2 板卡定义，Vivado 直接使用 `02_验证与工具/板卡构建/board_files`。在原工作目录运行时，保留已有的 `wired_led/board_files`。可以用 `--board-files` 指定其他版本，或设置 `EPV32_PYNQ_BOARD_FILES`、`EPV32_PYNQ_GCC_BIN` 和 `EPV32_PYNQ_VIVADO`，分别填写板卡定义目录、RISC-V GCC 的 `bin` 目录和 `vivado.bat` 文件路径。随包板卡定义来自 XilinxBoardStore 的 TUL 版本。板卡文件与许可（board_files/README.md）

板卡上的文件已是当前版本时，省略 `-Upload` 即可直接运行。

在板上通过 SSH 运行样本 3 和 9。

```bash
sudo bash -lc 'source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && python3 /home/xilinx/epv32-pynq/run_epv32.py 3 9'
```

样本编号范围为 `0–23`，省略时使用样本 `3`。终端打印 `EPV-SELFTEST fails=0`、`EQ01=1 EQ02=1`、`REF_OK=1` 和 `EPV32_PYNQ_OK` 表示指令自检通过，三种推理方式的 10 个分类分数逐项相同，且与参考输出一致。

## AutoTile 同固件对照

```powershell
python 02_验证与工具/板卡构建/build.py --autotile
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -Sample (0..23)
& './demo/pynq_z2/start_demo.ps1' -AutoTile -Open
```

比较固件在 `../04_本机运行/PYNQ-Z2/epv32_autotile_compare` 生成，上传到板卡的 `/home/xilinx/epv32-autotile/`。AutoTile 为两组卷积和激活生成代码，与手写 EPV 共用池化和分类。终端打印四种实现的总周期，以及 AutoTile 路径的分段周期。`AUTOTILE_DIFF=0` 表示这一路的两层卷积与激活、池化结果和分类分数均与标量 C 逐字节相同。

实板在 12.5 MHz 下运行了全部 24 张内置图。下表周期来自同一份比较固件，标量 C 与软件模拟列各取 24 张的中位数。实板原始输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile.txt）

| 实现 | 周期 | 板内推理时间 |
|---|---:|---:|
| 标量 C | 1,512,273 | 120.98 ms |
| 手写 EPV | 152,395 | 12.19 ms |
| EPV + AutoTile 卷积 | 49,984 | 4.00 ms |
| 软件模拟 | 2,754,485 | 220.36 ms |

用相同的广播卷积与激活比较第一层输入布局时，可以构建保留 16 通道填充的对照固件。

```powershell
python 02_验证与工具/板卡构建/build.py --autotile --padded-input
& './02_验证与工具/板卡构建/ssh_run.ps1' -AutoTile -PaddedInput -Upload -Sample (0..23)
```

这项实板对照的两个版本使用相同的图片、权重、核时钟、广播卷积与激活方式。第一层输入保留 16 通道时，整网用时 87,580 周期（7.01 ms）。使用紧凑 RGB 时，整网用时 49,984 周期（4.00 ms），减少 42.9%。第一层卷积与激活从 60,106 降到 22,519 周期。两版在 24 张图上的中间输出均与标量 C 逐字节一致，分类分数也与参考一致。填充版输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_padded.txt） · 紧凑版输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile.txt）

默认固件与比较固件使用同一块 FPGA。切换时关闭正在连接板卡的演示窗口，再从所选固件的入口启动。

### 卷积与激活融合对照

```powershell
python 02_验证与工具/板卡构建/build.py --autotile --compare-fusion
& './02_验证与工具/板卡构建/ssh_run.ps1' -AutoTile -CompareFusion -Upload -Sample (0..23)
```

同一份固件运行融合版和独立激活版。两版使用紧凑 RGB、相同权重、相同广播卷积，以及相同的池化与分类。独立激活使用 EPV 在原缓冲上处理，因而也可与融合版使用同样大小的缓冲。实板 24 张图均逐层一致，周期分别为 50,182 和 50,984，融合每张节省 802 周期（1.57%）。按两层输出大小计算，每张还省掉 1,664 字节的读写。融合实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_fusion.txt）

### 预先拼装紧凑 RGB

```powershell
python 02_验证与工具/板卡构建/build.py --autotile --prepack-rgb
& './02_验证与工具/板卡构建/ssh_run.ps1' -AutoTile -PrepackRgb -Upload -Sample (0..23)
```

第一层把 64 个 RGB 像素各拼装一次，卷积从 256 字节临时区读取对齐的 32 位数据。运算周期包含填充这块临时区的时间。第二层使用同一份卷积。实板 24 张图均逐层一致，整网从 49,984 周期降至 48,477 周期（3.88 ms），减少 3.01%。第一层从 22,519 周期降至 21,014 周期，固件镜像从 25,392 字节增至 25,412 字节。原实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile.txt） · 预拼装实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_prepack.txt）

### 同一固件的时钟对照

```powershell
python 02_验证与工具/板卡构建/build.py --autotile --prepack-rgb --clock-mhz 20
& './02_验证与工具/板卡构建/ssh_run.ps1' -AutoTile -PrepackRgb -ClockMHz 20 -Upload -Sample (0..23)
```

确认布线后的建立和保持裕量，再加载该配置。终端显示实板时钟。12.5、20 和 25 MHz 各测 24 张图，均为 48,477 周期，板内用时分别为 3.88、2.42 和 1.94 ms。25 MHz 的建立裕量为 6.169 ns、保持裕量为 0.048 ns。构建和运行命令的频率参数也可填写 25。20 MHz 实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_20mhz.txt） · 25 MHz 实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_25mhz.txt） · 25 MHz 布线时序（../../../03_实验与结果/文本与日志/pynq_z2__autotile_25mhz__timing_summary_routed.rpt）

### 本地图片与全测试集重放

在工程根目录运行以下命令，或双击 open_demo.cmd（../../demo/pynq_z2/open_demo.cmd）。网页开启后开始连接板卡和加载四区固件。

```powershell
& './demo/pynq_z2/start_demo.ps1' -Quadrants -Open
```

用刚生成的研发固件测试网页时，传入配置文件目录。网页打开后，程序会上传并加载该次构建。

```powershell
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 30 -LiveImageFolder 'epv32-cifar-live-research' -OverlayDirectory $build -Port 8769 -Open
```

也可以显式分两步执行，先部署并加载，再打开网页。若本次演示结束后需要回到原版，先关闭 8768 的启动窗口，再按下一段操作。

```powershell
$four = 'epv32-cifar-live-quadrants-30mhz'
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 30 -LiveImageFolder $four -ArtifactDirectory './03_实验与结果/results/pynq_z2/cifar_quadrants_30mhz' -Sample 0
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 30 -LiveImageFolder $four -Port 8768 -Open
```

恢复原全图池化版时，先从终端加载原配置，再访问 8767。若该网页尚未启动，用 `./demo/pynq_z2/start_demo.ps1 -Open` 打开。

```powershell
$boardFiles = '03_实验与结果/results/pynq_z2/cifar_optimized_30mhz'
$live = 'epv32-cifar-live-optimized-30mhz'
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 30 -LiveImageFolder $live -ArtifactDirectory $boardFiles -Sample 0,3
```

在工程根目录运行以上命令。两版的计时与存储比较见四区实板结果（../../../03_实验与结果/说明与报告/cifar_quadrants_20261203__README.md）。输入尺寸实验及构建（../../../03_实验与结果/说明与报告/cifar_resolution_20261202__README.md）

#### 原重训版

图像上传配置复用关键词版的 AXI 写入通路，保留片上 RAM 末尾 512 字节。每张图发送其中的 192 字节。24 张内置图仍可按编号运行。外部图片默认只执行 AutoTile，逐层对照可在网页上选择。

### 32 位图片写入实验

在 PYNQ-Z2 上，8×8 RGB 输入的 192 字节可用 48 次 32 位 AXI 写入送到原来的 512 字节输入区。ARM 仍通过 GPIO 控制 EPV32 的复位和启动。写入期间 EPV32 保持复位，原有的两字节写入也可用于同板比较。AMD AXI BRAM 控制器说明（https://docs.amd.com/v/u/en-US/pg078-axi-bram-ctrl）

从源码生成配置时，在联合训练研发版的构建命令（../../../03_实验与结果/说明与报告/cifar_joint_20261203__README.md#单独重建研发版）中增加 `--axi-word-input` 并指定新的 `--out` 目录。网页程序读取配置中的 `epv_input` 地址，在两种配置上使用同一上传和推理流程。

从源码库根目录运行以下命令，访问本机 8770 端口。关掉正在执行推理的另一个网页，再切换板卡配置。

```powershell
$overlay = (Resolve-Path '03_实验与结果/results/pynq_z2/cifar_joint_axi32_30mhz').Path
./demo/pynq_z2/start_demo.ps1 -LiveImageClock 30 -LiveImageFolder epv32-cifar-live-axi32-30mhz -OverlayDirectory $overlay -Port 8770 -Open
```

```powershell
python 02_验证与工具/板卡构建/build.py --autotile --prepack-rgb --live-image --clock-mhz 25
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 25 -Sample 0,3
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 25 -Open
```

新的 30 MHz 配置在板上的时钟是 30.303 MHz。可从随项目提供的配置直接部署，也可从新权重重新生成。两种方式都使用相同的说明书和启动入口。

```powershell
$weights = '03_实验与结果/源码快照/cifar_live_20261202__cifar_retrained_int8.h'
$boardFiles = '03_实验与结果/results/pynq_z2/cifar_retrained_30mhz'
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 30 -ArtifactDirectory $boardFiles -Sample 0,3
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 30 -Open
```

要重新生成时，运行 `python 02_验证与工具/板卡构建/build.py --autotile --prepack-rgb --live-image --clock-mhz 30 --cifar-weights $weights`，部署时使用生成文件所在目录。

另可用 `02_验证与工具/工具脚本/eval_cifar_board.py` 重放多伦多大学发布的 CIFAR-10 测试集 Parquet 文件。脚本记录每张图的实板周期、主机请求耗时、真实类别和十类原始分数，并通过独立的 Python INT8 计算逐项对照。安装 `pyarrow` 后运行。

```powershell
$credential = Import-Clixml -LiteralPath (Join-Path $env:LOCALAPPDATA 'EPV32-PYNQ-Z2/board-ssh.xml')
$env:EPV32_DEMO_USER = $credential.UserName
$env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
try {
    python 02_验证与工具/工具脚本/eval_cifar_board.py $testParquet --clock-mhz 30 --weights $weights --live-image-folder epv32-cifar-live-optimized-30mhz --output cifar_board.csv
} finally {
    Remove-Item Env:EPV32_DEMO_USER,Env:EPV32_DEMO_PASSWORD
}
```

#### 12×12 分辨率试验

该配置在同一验证集上完成 4,000 张实板上传。用下列命令部署和打开网页。样本 0、1 是固件内置的验证图，网页上的 CIFAR-10 样本由主机按 12×12 处理后上传。

```powershell
$live = 'epv32-cifar-live-12x12-30mhz'
$boardFiles = '03_实验与结果/results/pynq_z2/cifar_12x12_30mhz'
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 30 -LiveImageFolder $live -ArtifactDirectory $boardFiles -Sample 0,1
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 30 -LiveImageFolder $live -Port 8768 -Open
```

## 同一卷积固件的原生执行与软件回退

```powershell
python 02_验证与工具/板卡构建/build.py --fallback native
& './02_验证与工具/板卡构建/ssh_run.ps1' -Fallback native -Upload
python 02_验证与工具/板卡构建/build.py --fallback software
& './02_验证与工具/板卡构建/ssh_run.ps1' -Fallback software -Upload
```

两种配置加载相同的 5,275 字节固件，在 12.5 MHz 处理相同输入。原生执行需 30,023 周期，关闭 EPV 后由机器模式异常处理程序逐条模拟，需 2,346,135 周期并处理 5,442 次异常。两种配置的 256 字节输出逐项一致，均通过标量参考比较。终端给出完整的十六进制输出。实板原生输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_native.txt） · 实板回退输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_software.txt）

在两条构建命令上加 `--fallback-selftest`，会在卷积前运行指令自检与三值点积测试。两种实板配置加载相同的 11,216 字节固件，关闭扩展后处理 7,093 次异常，覆盖全部 18 条指令，其中三值点积为 275 次。原生与回退的自检均通过，卷积输出逐字节一致。同步存储仿真复现了两种配置的输出与异常次数。构建后通过 `-ArtifactDirectory` 指定带自检的配置目录，即可用同样的运行命令加载。实板原生自检（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_all18_native.txt） · 实板回退自检（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_all18_software.txt） · 回退仿真（../../../03_实验与结果/文本与日志/sim__epv_fallback_all18_software.txt）

随包附带两种预编译配置，可在现场直接运行。

```powershell
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -Fallback native -ArtifactDirectory 03_实验与结果/results/pynq_z2/fallback_selftest_native
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -Fallback software -ArtifactDirectory 03_实验与结果/results/pynq_z2/fallback_selftest_software
```

## 从 WAV 输入运行关键词模型

```powershell
python 02_验证与工具/板卡构建/build.py --kws
$wav = (Get-ChildItem -LiteralPath '03_实验与结果/results/bench/kws/samples/wavs/yes' -Filter '*.wav' | Sort-Object Name | Select-Object -First 1).FullName
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -KwsWav $wav
```

电脑读取 WAV 并计算 32 × 16 个 INT8 特征。PYNQ 的 ARM 经 AXI 把 512 字节特征写入片上内存预留区，再启动 EPV32。EPV32 分别以标量 C 和扩展指令执行完整模型，终端显示周期、类别、分类分数和逐层差异字节数。处理 16 kHz WAV 需要 NumPy，其他采样率的 WAV 还需要 SciPy。

默认权重用于功能对照，来自工程已有的未训练模型。用 16 条归档录音和公开测试集每类 1 条录音实测，28 条的 12 类分数均匹配独立 Python 计算，标量 C 与 EPV 的输出逐层一致。逐通道卷积和平均池化连续累加后，EPV32 每条执行 228,428 周期（18.27 ms），比原固件少 26.90% 周期，中位加速比 4.50 倍。ARM 写入特征的中位数为 2.72 ms，单独计时。同一固件的 16 条配对对照中，直接写 PYNQ MMIO 映射寄存器将写入中位数由 8.05 ms 降至 2.80 ms，分类分数全部一致。实板 WAV 输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_kws_accumulated.txt） · 原固件 WAV 输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_kws_wav.txt） · 寄存器写入对照（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_kws_mmio.txt） · PYNQ MMIO 接口（https://pynq.readthedocs.io/en/v3.1/pynq_package/pynq.mmio.html）

配对训练后，单段模型的 INT8 准确率为 74.52%，双段为 75.01%，双段浮点为 76.28%。双段 INT8 权重在 25 MHz 实板重放了全部 4,890 条公开测试录音，正确识别 3,668 条，板内推理每条为 9.15 ms。各层与标量 C 一致，58,680 个分类分数与 Python 逐项一致。软件评测（../../../03_实验与结果/结构化记录/kws__wuzhen_50487971_pool2__eval.json） · 实板汇总（../../../03_实验与结果/结构化记录/kws__wuzhen_50487971_pool2__board_eval.json） · 实板逐条输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_kws_pool2_full_25mhz.txt）

引入 AutoTile 两层逐通道卷积后，同权重、25 MHz 的整网从 228,691 降至 147,319 周期。当前版本还让两层逐点卷积在一段录音的 32 个时间步之间共用权重，整网降至 75,739 周期（3.030 ms）。完整重放 4,890 条，识别正确 3,668 条，58,680 个分数与整数参考一致。比较模式会列出七层各自的周期。使用 `--no-kws-generated-depthwise` 可比较手写逐通道卷积。当前实板结果与命令（../../../03_实验与结果/说明与报告/adaptive_20261204__README.md） · 上一版实测（../../../03_实验与结果/说明与报告/engineering_final_20261204__README.md）

```powershell
python 02_验证与工具/工具脚本/train_kws.py export --bundle 03_实验与结果/results/bench/kws/wuzhen_50487971_pool2 --out '../04_本机运行/PYNQ-Z2/kws_wuzhen_firmware'
python 02_验证与工具/板卡构建/build.py --kws '../04_本机运行/PYNQ-Z2/kws_wuzhen_firmware' --clock-mhz 25
& './02_验证与工具/板卡构建/ssh_run.ps1' -ClockMHz 25 -Upload -KwsWav $wav
```

将 Speech Commands v0.02 公开测试包（https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz） 解压到 `$testRoot`，可使用随包提供的实板配置按目录和文件名重放整套录音。命令为每条录音输出推理周期、分类、全部分数和逐层比较结果。固件已上传时，后续回放可省略 `-Upload`。

```powershell
& './02_验证与工具/板卡构建/ssh_run.ps1' -ClockMHz 25 -KwsTestRoot $testRoot -Upload `
    -ArtifactDirectory 03_实验与结果/results/pynq_z2/kws_pointwise_25mhz |
    Set-Content -Encoding UTF8 '../04_本机运行/PYNQ-Z2/kws_official_board.txt'
```

带上同一份量化包，可以核对每条录音的分类和全部分数，并复算准确率。

```powershell
python 02_验证与工具/工具脚本/verify_kws_board.py --bundle 03_实验与结果/results/bench/kws/wuzhen_50487971_pool2 `
    --capture '../04_本机运行/PYNQ-Z2/kws_official_board.txt' --test-root $testRoot
```

在超算上以已训练的重加权模型运行下列命令，可复现校准选择。程序按训练样本计算激活范围，只在验证集比较组合，选定后评测公开测试包。`TRAIN_ROOT` 是官方训练包的解压目录，`TEST_ROOT` 是公开测试包的解压目录。

```bash
base=03_实验与结果/results/bench/kws/wuzhen_50485084_balanced
python 02_验证与工具/工具脚本/kws_calibrate.py --train "$TRAIN_ROOT" --test "$TEST_ROOT" \
    --checkpoint "$base/model.pt" --original "$base" --out ./kws_calibrated
```

### 连续录音与麦克风

每隔 250 ms 向板卡发送最近 1 秒的音频特征。连续两个窗口将 `yes` 排在首位时触发一次，连续两个窗口未识别为 `yes` 后可再次触发。一次连接中反复加载特征，终端给出音频时间、板内周期和主机本次等待时间。

25 MHz 的连续推理配置使用既有样本输入选择执行方式。连续模式只执行 EPV，单条和全量对照命令执行标量 C 与 EPV 两路。单段模型的三种配置使用同一段 20 分 25 秒的录音，4,897 个窗口的分类分数全部一致。主机单窗等待中位数由 71.38 ms 降至 28.40 ms，将读取完成状态的间隔缩至 2 ms 后降至 18.92 ms。连续评测（../../../03_实验与结果/结构化记录/kws__continuous_20261202__comparison.json） · 实板输出（../../../03_实验与结果/文本与日志/board__pynq_z2_20261202_kws_stream_epv2.txt）

```powershell
$continuousWav = '03_实验与结果/图像与音频/kws__samples__demo_replay.wav'
& './02_验证与工具/板卡构建/ssh_run.ps1' -ClockMHz 25 -Upload -KwsStreamWav $continuousWav `
    -ArtifactDirectory 03_实验与结果/results/pynq_z2/kws_stream_25mhz
& './02_验证与工具/板卡构建/ssh_run.ps1' -ClockMHz 25 -KwsMicrophone
```

随包短录音（../../../03_实验与结果/图像与音频/kws__samples__demo_replay.wav）依次使用 Google Speech Commands v0.02 样本中的 `no/012c8314_nohash_0.wav`、`yes/004ae714_nohash_0.wav`、`yes/00f0204f_nohash_0.wav`，各段之间插入静音。它供现场说明连续回放用法。

`kws_stream_25mhz` 是连续演示默认使用的单段配置。同一段连续录音中，单段检出 33/64 个目标词，无目标词部分误触发 4 次。双段检出 40/64 个，误触发 11 次，主机单窗用时中位数为 19.43 ms。使用双段回放时，上传 `03_实验与结果/results/pynq_z2/kws_pool2_25mhz` 并通过 `-KwsTriggerProfile` 加载 `03_实验与结果/结构化记录/kws__wuzhen_50487971_pool2__trigger_profile.json`。双段回放汇总（../../../03_实验与结果/结构化记录/kws__wuzhen_50487971_pool2__board_stream.json）

`$continuousWav` 指向至少 1 秒的 PCM WAV。麦克风模式使用 Python 的 `sounddevice` 和主机默认输入，要求支持 16 kHz 单声道。按 Ctrl+C 结束麦克风模式。长录音评测可用 `python 02_验证与工具/工具脚本/kws_stream_eval.py prepare --test-root $testRoot --out $streamDir` 生成，回放后用 `python 02_验证与工具/工具脚本/kws_stream_eval.py score --manifest $manifest --capture $capture` 统计触发情况。可用 `tune` 在独立录音上选择时间间隔与触发规则，并通过 `-KwsTriggerProfile` 加载选择结果。

Windows 可将麦克风依赖安装到指定目录，再给当前 PowerShell 会话设置模块搜索路径。以下路径以项目根目录为起点。

```powershell
python -m pip install --cache-dir '../04_本机运行/PYNQ-Z2/pip_cache' --target '../04_本机运行/PYNQ-Z2/host_audio_python' sounddevice
$env:PYTHONPATH = "../04_本机运行/PYNQ-Z2/host_audio_python;$env:PYTHONPATH"
```

同一录音的多份实板输出可用 `compare` 核对窗口时间、分数和触发结果，再用指定量化模型逐项比较 Python 分数。

### 单段与双段的训练对照

`--pool-bins 2` 将卷积的 32 个时间位置分成两段，汇总后拼成 32 维输入供全连接层使用。它保留 16 通道卷积，INT8 权重增加 192 字节。可用 `--initialize` 指定同一份已训练的浮点权重，分别以 `--pool-bins 1` 和 `--pool-bins 2` 训练。双段的两个全连接权重块各取原权重的一半，初始化时与单段模型计算等价。后续量化、导出和实板构建沿用上面的命令。

乌镇的配对训练使用下列参数。两套模型各完成 40 轮，沿用同一数据划分、初始化和批次顺序，按验证集各类召回率的平均值选权重。

```bash
initial=03_实验与结果/模型与权重/kws__wuzhen_50485084_balanced__model.pt
for bins in 1 2; do
    mkdir -p "pool$bins"
    python 02_验证与工具/工具脚本/train_kws.py train --data-root "$TRAIN_ROOT" --initialize "$initial" \
        --pool-bins "$bins" --balance-classes --cache-features --workers 24 \
        --epochs 40 --lr 0.0005 --state-out "pool$bins/model.pt" \
        --metrics-out "pool$bins/train.json" --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
done
```

拿到其他量化结果后，可以导出到独立目录，再使用该目录构建固件。

```powershell
python 02_验证与工具/工具脚本/train_kws.py export --bundle '../04_本机运行/PYNQ-Z2/kws_trained_bundle' --out '../04_本机运行/PYNQ-Z2/kws_trained_firmware'
python 02_验证与工具/板卡构建/build.py --kws '../04_本机运行/PYNQ-Z2/kws_trained_firmware'
& './02_验证与工具/板卡构建/ssh_run.ps1' -Upload -KwsWav $wav
```
