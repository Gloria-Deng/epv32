# 决赛工程复现

**选择入口**　只看成果打开 PDF 或视频。不接板的网页由本机真实运算。8×8 现场选号运行终端，浏览器普通上传使用 12×12。所有命令都在解压后的工程根目录运行。

正式报告（../../../技术文档/参赛项目设计报告.pdf）　答辩 PPT（../../../../答辩材料/答辩PPT.pptx）　视频（../../../../演示视频/演示视频.mp4）　操作单（../../../../答辩材料/现场操作单.md）　16 分钟主讲稿（../../../../答辩材料/16分钟主讲稿.md）　问答（../../../../答辩材料/技术问答.md）　可选字幕（../../../../演示视频/演示旁白.srt）

第一层、第二层和万图复算（conv1/README.md）　实际操作、等待和错误分析（experience/README.md）　同图选题（../../../../答辩材料/24张样图周期挑战.html）　读取示意（../../../../答辩材料/36项权重缓冲图解.html）　同车三次分类（experience/三次取框.html）

## 直接演示

使用 Windows x64、Python 3.11 和 PowerShell 7。完整解压到一个短目录，打开能看见 README、demo、tools 的目录。确保 pip 第一次安装可联网。本次用 Windows 上的 Edge 显示网页。

~~~powershell
py -3.11 -m venv .venv
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
& $py -m pip install -r demo/pynq_z2/requirements.txt
& $py -m pip check
.\demo\pynq_z2\open_showcase_demo.cmd
~~~

- 看到“本机 INT8”后点 00 和“运行本机推理”。随后上传 00.png（../../demo/pynq_z2/static/samples/00.png），核对猫和同一组十类分数。该模式做单遍运算。
- 到“关键词语音”试听第一条，点识别，显示 down。第八条 no 会误判 down。夜间道路选第一张，点“自动选框并分类”，再点“按自动框原坐标重算”，核对输入和分类分数一致。第四张皮卡可再按标注框重算。
- 直接演示依赖（../../demo/pynq_z2/requirements.txt）用 Flask 3.1.3、NumPy 2.4.6、Pillow 13.0.0、Paramiko 5.1.0、OpenCV 5.1.0.95、ONNX Runtime 1.32.0、SciPy 1.17.1。道路定位需 ONNX Runtime，非 16 kHz WAV 重采样需 SciPy。板卡连接使用 Paramiko。启动普通网页不需要 pandas、psutil、Playwright、Vivado 或大样本。

## 接板与现场选号

接通 PYNQ-Z2 和网线，默认地址 192.168.2.99。已有工作区按目录向上查找 04_本机运行/本机配置/board-ssh.xml，也可使用当前 Windows 账户的本机配置。初次在其他电脑使用，请按板卡配置说明（../../../02_验证与工具/flow/pynq_z2/README.md）保存该机的登录文件。不要把登录文件放入解压目录。

先在服务窗口按 Ctrl+C 退出电脑演示，或直接关闭该服务窗口。启动命令与网页服务分别占用板卡，完成一个再做下一个。若使用已有标准位置，可直接双击 open_demo.cmd（../../demo/pynq_z2/open_demo.cmd）。另存时在以下命令末尾加 `-CredentialPath $loginFile`，其中 `$loginFile` 是原文件位置。

~~~powershell
pwsh -File 02_验证与工具/tools/show_finals.ps1 -Sample 8
pwsh -File 02_验证与工具/tools/show_finals.ps1 -Single12
pwsh -File demo/pynq_z2/start_demo.ps1 -Quadrants -Open
~~~

第一条可将 8 换成 0 至 23 的任意整数，原版和新版共用一次硬件配置。08 号首遍鸟猫狗并列，镜像后为猫，两套程序 56,421 → 22,464 周期。第二条固定为网页 00 的 12×12 单遍，整图 34,784。第三条开启网页（http://127.0.0.1:8768/）。核对“实板已连接”后，普通上传 00、第一段 down、再上传 00，三次写入为零。不要先点内置图。

### 断线处理卡

1. 先看左上和刚返回的来源。若显示“本机 INT8”，先按本机推理讲解。
2. 查看电源、网线和板卡地址，结束仍在占板的另一个程序。
3. 原实物服务还在并显示“重连”时，点原页的“重连”。等到显示“实板已连接”。
4. 再传同一张 00，确认猫 11 分和整图 34,784 周期。重新连接后请求编号从头开始。
5. 需要完全离线时先关闭原服务。两个常用入口都占用 8768，再开 open_showcase_demo.cmd（../../demo/pynq_z2/open_showcase_demo.cmd）。纯离线启动不主动连板。
6. 恢复实物时先关离线窗口，再用 open_demo.cmd（../../demo/pynq_z2/open_demo.cmd） 或指定原登录文件启动，复查同一张图。

失联演练（experience/reconnect.csv）由脚本模拟通信中断，允许回到电脑时有结果，严格实物方式收到 503，随后真实重连 28.225 秒，首尾分数一致。这次没有物理拔线。网页初次装载、连接恢复与正常推理分别计时。

## 批量评估

在新终端先切到工程根目录。以下使用前面建立的 .venv。评估依赖（../../../02_验证与工具/tools/requirements-finals.txt）增装 pandas 3.1.2 和 psutil 7.2.2，后者用于连续道路等命令采集主机占用。图片、道路和语音样例已随包提供。

~~~powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
& $py -m pip install -r 02_验证与工具/tools/requirements-finals.txt
$dest = Join-Path $env:TEMP ('epv32-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $dest | Out-Null
& $py 02_验证与工具/tools/finals_demo.py --output "$dest/demo.csv"
& $py 02_验证与工具/tools/finals_requests.py --out $dest
& $py 02_验证与工具/tools/finals_summary.py --out $dest
& $py 02_验证与工具/tools/finals_summary.py --balanced --out $dest
& $py 02_验证与工具/tools/finals_cycles.py
~~~

前两项实际执行电脑推理。三种尺寸各 24 张共 72 张，逐一上传同图，另有 33 张道路原图，15 个有效框可重放。合计对照 105 组十类分数。语音另有 16 段逐一选择和上传，另查 8 kHz 转换。后面三条只读包内测量统计，重算两档一万张和 12×12 权重缓冲的周期差。

### 实板逐项执行

接板的 Python 命令需要当前进程的连接变量。若启用了 PowerShell 7，按下例从原文件只读载入。完成后退出该终端。无论是否带 `--live`，同一时间只让一个程序控制实物。完整方法和用时见实测命令（experience/README.md#复现命令）。

~~~powershell
$loginFile = & './02_验证与工具/flow/pynq_z2/resolve_board_credential.ps1'
$credential = Import-Clixml -LiteralPath $loginFile
$env:EPV32_DEMO_USER = $credential.UserName
$env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
& $py 02_验证与工具/tools/finals_demo.py --live --output "$dest/board.csv"
& $py 02_验证与工具/tools/finals_reconnect.py --out $dest
~~~

从其他位置直接指定 `$loginFile` 可替代第一行。连续语音的 PowerShell 程序还支持自己的 `-CredentialPath` 参数。

## 从源码生成程序

使用 RISC-V 交叉编译工具与 Verilator 配置（../../../02_验证与工具/flow/toolchain_env.py）。安装 MSYS2 的 Bash、Make、RISC-V 裸机工具链和编译所需的 C++ 工具。工具不在 PATH 时按实际位置指定 EPV32_TOOLCHAIN_DIR、EPV32_BASH、VERILATOR_BIN 或 VERILATOR_ROOT。激活当前环境，子脚本会以 python 调用构建器。

~~~powershell
. .\.venv\Scripts\Activate.ps1
pwsh -File 02_验证与工具/tools/finals_build.ps1 -Work "$dest/build"
~~~

输出目录下 row 为原程序，fixed 只改第二层，final 为正式两层优化程序，mid 仅做分差 4 对照。检查 final/shared 中的 resident.bin，28,480 B。编译不需全量图片。加 `-AllCandidates` 可生成 20 套程序，仿真、逐层分数、开关缓冲和两档实际运行见候选说明（conv1/README.md#复现步骤）。本次没有变更处理器 RTL。若需重新生成三套硬件另用 Vivado 2026.1，参阅早期硬件重建（../bench/night_road_next10/day15_release/bitstream_rebuild/README.md）。

## 哪些材料在包外

| 需要复现的内容 | 外部输入 |
|---|---|
| 现有 8×8 万图均值、权重差值、单次图声与道路示例 | 无需大样本 |
| 逐图重新计算、实板重跑和首层仿真 | `$data` 指向当前复现输入/epv32_cifar102_adaptation/all_sources.npz。8×8 万图为其中前 10,000 张 |
| 镜像另选集 | `$other` 指向决赛优化/CINIC10另选/cinic_imagenet_test.npz |
| 896 张原图 | `$jpeg` 为按普通文件清单恢复的两组 Open Images 原名 JPEG 所在目录 |
| 另选道路 | `$dataRoot` 指向 03_开发复现，`$otherRoad` 指向其中决赛优化/另选道路 |
| 孤立词、连续输入 | `$test` 为 4,890 条测试音频，`$speech` 为完整版 Speech Commands v0.02，`$noise` 为三条 ESC-50 吸尘器声的目录 |
| 旧工程默认重建 | 首页（../../../README.md#五-复现已有工程）指定的航拍样本/final_images，共 12 张 NAT。完整旧流程在其他副本执行，使用原有工具环境 |

原有大样本与另选集分开比较。全量复算 `& $py 02_验证与工具/tools/finals_check.py $data` 检查三个尺寸。镜像策略由 `& $py 02_验证与工具/tools/finals_mirror.py $data --other $other` 复算。早期三套硬件各 32 个输入与本次两档各一万张的对照分开记录。
