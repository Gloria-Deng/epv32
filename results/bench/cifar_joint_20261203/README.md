# 四区联合训练与卷积权重复用

## 准确率实验

沿用 CIFAR-10 官方训练部分的 46,000 张训练图、4,000 张验证图，以 2,048 张训练图确定整数缩放。各组从同一份卷积权重和同一份四区分类层初始化出发。联合训练更新两层卷积与分类层，固定卷积组仅更新分类层。每种方法用整数验证结果选择参数，随后才测试官方的 10,000 张图。

| 初始化 | 只训分类层 | 联合训练 | 知识蒸馏 | 加倍训练时间 |
|---|---:|---:|---:|---:|
| 四区正式版的卷积权重 | 2,189 | **2,309** | 2,321 | 2,311 |
| 第二次初始化的卷积权重 | 2,157 | **2,280** | 2,262 | 2,279 |

同一批 4,000 张验证图上，第一组联合训练比同组只训分类层改对 385 张、改错 265 张。第二组改对 357 张、改错 234 张。32×32 教师模型正确 3,276 张。蒸馏和延长训练在两组中的效果方向相反，因此选用第一组普通联合训练所得模型。学生仍使用两层卷积和四区分类层。[训练结果](training_summary.csv) · [逐类变化](training_changes.csv) · [蒸馏对照](distillation_summary.csv) · [延长训练](longer_training_summary.csv)

## 加速机制

原实现按像素读取卷积权重。新实现每次处理两个相邻像素的八个输出通道。两个向量寄存器存激活，一个存权重，四个存累加值。每次读取的 16 字节权重供两个像素各做一次乘加。第一层权重向量读取数从 1,296 降为 648，第二层从 2,304 降为 1,152。重量化后，`XMV` 将卷积输出的四个字节取到通用寄存器，再用单次字写入存入内存。[AutoTile 生成代码](../../../tools/autotile/codegen.py)

同时修正了同步内存上的 `LVB`。紧邻地址计算指令时，原版在核完成访问检查后再次采集已变化的转发值，可能造成同一次向量读取的前后数据来自两个地址。修订后在首次采集时保留地址，四次读字完成后再释放。用同一份双层复用固件在板级仿真比较，首张图第一层差异从 51 字节降至 0，第二层从 178 字节降至 0。[读地址逻辑](../../../rtl/epv32_epv.v) · [四种实现的板级仿真](../../../tb/pynq_cifar_compare.v)

## 同一块 PYNQ-Z2 的四组实测

实读时钟为 30.30303 MHz。四组均使用修订后的同步内存逻辑、8×8 输入和同一批 10,000 张 CIFAR-10 官方测试图。每组 100,000 个分类分数与 Python 整数参考逐项一致。

| 权重与卷积实现 | 正确张数 | 第一层周期 | 第二层周期 | 池化与分类周期 | 整网周期 | 板内时间 |
|---|---:|---:|---:|---:|---:|---:|
| [正式版权重，按像素读取](board_original.csv) | 5,354（53.54%） | 21,019 | 22,932 | 811 | 44,762 | 1.477 ms |
| [正式版权重，相邻像素复用](board_original_paired.csv) | 5,354（53.54%） | 13,752 | 16,192 | 812 | 30,756 | 1.015 ms |
| [联合训练权重，按像素读取](board_joint.csv) | 5,543（55.43%） | 21,019 | 22,932 | 811 | 44,762 | 1.477 ms |
| [联合训练权重，相邻像素复用](board_improved.csv) | 5,543（55.43%） | 13,752 | 16,192 | 812 | 30,756 | 1.015 ms |

固定权重更换卷积实现时，整网周期减少 31.29%，对应 1.46 倍板内提速。同一批图换用联合训练权重后，原先分错的 910 张改对，原先分对的 721 张改错，净增 189 张。十类里有九类改善，其中马多认对 50 张、卡车多认对 40 张，小汽车少认对 2 张。猫仍只有 382 / 1,000 张认对，最常被分到狗类，共 204 张。[四组逐图结果和逐类汇总](summary.json)

## 同一板级仿真环境的四组对照

四组均在模拟 PYNQ-Z2 的同步片上内存和控制接口下读取同一批 CIFAR-10 官方测试图。每组 10,000 张，板级仿真的 100,000 个分类分数与整数参考逐项一致。耗时按 FPGA 布线报告的 30.303 MHz 换算。

| 版本 | 正确张数 | 仿真周期 | 按设计时钟换算 |
|---|---:|---:|---:|
| [正式版权重，按像素读取](pynq_sim_original.txt) | 5,354（53.54%） | 44,762 | 1.477 ms |
| [正式版权重，相邻像素复用](pynq_sim_original_paired.txt) | 5,354（53.54%） | 30,756 | 1.015 ms |
| [联合训练权重，按像素读取](pynq_sim_joint_original.txt) | 5,543（55.43%） | 44,762 | 1.477 ms |
| [联合训练权重，相邻像素复用](pynq_verilator_full.txt) | 5,543（55.43%） | 30,756 | 1.015 ms |

联合训练版镜像为 26,444 B，静态存储 5,320 B，可供栈使用 16,876 B。FPGA 使用 12,255 个 LUT、3,762 个寄存器、12.5 个块 RAM 单元和 20 个 DSP。建立裕量 1.147 ns，保持裕量 0.023 ns。[FPGA 配置与布线报告](../../pynq_z2/cifar_joint_30mhz/)

第二层复用已有实板对照。正式版权重在相同实板时钟下，44,720 周期降至 38,016 周期，两版在完整测试集上的 100,000 个分数逐项相同。[仅优化第二层的实板输出](second_layer_only.csv) · [重建版逐层复验](rebuilt_builtin.txt)

## 从源码重建和运行

在 Windows 电脑解压研发实板版后，可从包根目录执行[复测脚本](../../../tools/reproduce_cifar_board.ps1)。先按[PYNQ-Z2 首次连接说明](../../../flow/pynq_z2/README.md#首次连接)配置 SSH。包内已有[四组可加载的 FPGA 配置](../../pynq_z2/cifar_joint_30mhz/)，可直接复测。仅在从源码重建时需要准备 PYNQ-Z2 的板卡定义、RISC-V GCC 与 Vivado。相关路径见[构建说明](../../../flow/pynq_z2/README.md#早期内置样本版)。

本次复现使用 Vivado 2026.1、RISC-V GCC 16.1.0、PYNQ 3.1.1 和 Python 3.11。网页测量使用 Edge 与 Playwright 1.65.3。

测试数据使用[多伦多大学 CIFAR-10 仓库的 `test-00000-of-00001.parquet`](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b27149/plain_text)。在以下示例中，把下载文件和实测输出都放到一个独立目录。安装 Python 依赖后，先跑 8 张图，再使用随包配置跑完整实验。运行期间让同一块 PYNQ-Z2 只接受这套程序的请求。

```powershell
python -m pip install numpy pillow paramiko flask pyarrow playwright
$work = 'E:/codexproject/epv32_joint_reproduction'
$test = Join-Path $work 'test-00000-of-00001.parquet'
$runner = './tools/reproduce_cifar_board.ps1'
& $runner -Stage Sample -Dataset $test -OutputDirectory $work
& $runner -Stage Full -Variant all -Dataset $test -OutputDirectory $work
& $runner -Stage Browser -OutputDirectory $work
```

`Full` 逐组运行同一份 10,000 张图并核对时钟，每组写出一个逐图 CSV。12 月 3 日发布的研发包包含上文四组，12 月 4 日起源库的 `-Variant all` 还包括[滑动窗口卷积](../cifar_sliding_20261204/README.md)。中途断开时，可用 `-Variant` 指定未完成的一组。`Browser` 使用 Edge，每版上传同样的 25 张图两次，并将逐次时间写入 `web.csv`。板卡地址或登录文件与默认设置不同时，可指定 `-BoardAddress`、`-CredentialPath`。

### 从源码重新生成四组配置

`$boards` 指向包含 `pynq-z2` 子目录的 Vivado 板卡定义目录。生成的配置分别位于 `overlays/original`、`overlays/original_paired`、`overlays/joint` 和 `overlays/improved`。新版源库还会生成 `overlays/sliding`。从相同的输出目录执行测量时，脚本会选用刚构建的配置。也可通过 `-OverlayRoot` 指向一份已有的构建目录。

```powershell
$boards = $env:EPV32_PYNQ_BOARD_FILES
$rebuilt = Join-Path $work 'rebuilt'
& $runner -Stage Build -Variant all -BoardFiles $boards -OutputDirectory $rebuilt
& $runner -Stage Full -Variant all -Dataset $test -OutputDirectory $rebuilt
& $runner -Stage Browser -OutputDirectory $rebuilt
```

独立复验从研发实板版解压到空目录，使用公开下载的测试集重新生成并上板运行四组配置。四组均满足布线时序，FPGA 配置数据与随包版本逐字节一致。板上每组跑完 10,000 张图，400,000 个分类分数和逐层周期与此前的实板结果一致。[独立复验汇总](standalone_summary.json)

使用重建后的原卷积对照和研发版，各通过 Edge 上传相同的 25 张图两次。点击到分类结果进入绘制的中位数分别为 17.70 和 14.60 ms，第 95 百分位为 25.84 和 25.61 ms。[100 次独立网页测量](standalone_web.csv)

### 单独重建研发版

以下命令在项目源库根目录用 PowerShell 执行。`$boards` 指向包含 `pynq-z2` 子目录的位置。Vivado 与 RISC-V GCC 路径可按[构建说明](../../../flow/pynq_z2/README.md)指定。

```powershell
$boards = $env:EPV32_PYNQ_BOARD_FILES
$result = 'results/bench/cifar_joint_20261203'
$out = 'E:/codexproject/epv32_joint_reproduction'
$buildOptions = @('--autotile', '--prepack-rgb', '--rowwise-conv2', '--unroll-conv2',
    '--live-image', '--clock-mhz', '30', '--cifar-weights', "$result/cifar_int8.h",
    '--quadrant-head', "$result/cifar_quadrants.npz", '--board-files', $boards, '--jobs', '2')
python -B flow/pynq_z2/build.py @buildOptions --paired-conv1 --paired-conv2 --out $out
& './demo/pynq_z2/start_demo.ps1' -LiveImageClock 30 -LiveImageFolder 'epv32-cifar-live-joint-30mhz' -OverlayDirectory $out -Port 8769 -Open
```

既有四区权重与分类层可从[四区正式版说明](../cifar_quadrants_20261203/README.md)找到。省略两个 `--paired-conv` 参数可回到按像素读取权重的实现，仅打开 `--paired-conv2` 可单独比较第二层。全量板上评测使用 [CIFAR-10 官方数据](https://www.cs.toronto.edu/~kriz/cifar.html)的 Parquet 镜像，运行 [逐图实板校对](../../../tools/eval_cifar_board.py)。和分类层一起发布的 [浮点模型](model.pt) 用于后续重训。

从另一个解压目录执行上述构建。得到的 26,444 B 固件和 FPGA 配置数据均与随包文件逐字节一致。把独立构建的配置加载至实板，24 张内置图的四种执行方式全部通过逐层和参考输出比对。AutoTile 相对标量 C 的整网加速比中位数为 49.35 倍。再从新启动的网页上传官方测试图 5327，识别为飞机，30,756 周期，十类分数与全量实板记录逐项一致。[24 张内置图的实板输出](improved_builtin.txt) · [独立重建后的网页上传](independent_web.txt)

如需在布线前验证，可以先加 `--prepare-only` 生成固件，再在同一构建目录运行板级仿真。默认运行固件的首张内置图片。加 `+all-samples` 运行全部 24 张，比较四种实现、逐层结果和参考分数。[24 张板级仿真结果](pynq_verilator_builtin_24.txt)

```powershell
$test = (Resolve-Path 'tb/pynq_cifar_compare.v').Path
Push-Location (Join-Path $out 'src')
try {
    $rtl = (Get-ChildItem -Filter '*.v').FullName
    iverilog -g2012 -s pynq_cifar_compare -I. -o board_compare.vvp $rtl $test
    vvp board_compare.vvp
} finally { Pop-Location }
```

### 重跑训练和知识蒸馏

从同一[数据仓库](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b27149/plain_text)获取 `train-00000-of-00001.parquet`，放在 `$work` 下。安装 PyTorch 后，从研发包根目录运行以下命令。训练过程按预定验证集选择模型，随后才能用独立测试集做实板评估。

```powershell
python -m pip install torch
$train = Join-Path $work 'train-00000-of-00001.parquet'
$initial = 'results/bench/cifar_live_20261202/cifar_retrained.pt'
python -B tools/train_cifar_retrained.py $train --validation-only --seed 20261203 --out "$work/seed2"
python -B tools/train_cifar_quadrants.py $train --initial $initial "$work/seed2/cifar_retrained.pt" --out "$work/training"
python -B tools/train_cifar_teacher.py $train --out "$work/teacher"
python -B tools/train_cifar_quadrants.py $train --initial $initial "$work/seed2/cifar_retrained.pt" `
    --out "$work/training" --teacher "$work/teacher/teacher_scores.pt" --modes distilled
```

每种训练方法输出逐图验证结果。`training/init1_joint` 导出的 `cifar_int8.h` 和 `cifar_quadrants.npz` 可分别传给 `build.py` 的 `--cifar-weights` 与 `--quadrant-head`。比较两组初始化时，查阅 `training/summary.csv` 和 `training/summary_distilled.csv`。

## 网页分段时间

快速识别把三段周期和十类分数按固定格式一次回传，共 26 字节。逐层对照仍提供完整计算过程。网页从点击「运行实板推理」计时，结束于分类结果进入下一次页面绘制。图片预处理、电脑向板卡发送请求至收到分数、板内推理及浏览器绘制分别记录。板卡请求已经包含板内推理。首次建立连接、加载 FPGA 配置和打开网页单独测量。[测量程序](../../../tools/bench_cifar_web.py)

按「原卷积、双层复用、双层复用、原卷积」的顺序分四次测量。每次在同一台电脑的 Edge 浏览器上传相同 25 张图。两版均使用 26 字节回传。下表单位为毫秒。板卡请求包含 ARM 等待，以及输入传输和结果读回。[100 次上传读数](web.csv)

| 阶段 | 原卷积中位数 | 原卷积 P95 | 研发版中位数 | 研发版 P95 |
|---|---:|---:|---:|---:|
| 点击到分类结果进入下一次绘制 | 14.00 | 17.40 | 13.10 | 15.79 |
| 浏览器发出请求到读完响应 | 11.50 | 14.77 | 11.00 | 12.72 |
| 图片预处理 | 0.45 | 1.21 | 0.42 | 0.87 |
| 电脑向板卡发送请求到收到分数 | 5.70 | 7.59 | 6.25 | 7.83 |
| ARM 等待 FPGA 完成 | 1.92 | 1.93 | 1.92 | 1.94 |
| ARM 读取结果 | 0.36 | 0.37 | 0.37 | 0.39 |
| 浏览器收到响应到下一次绘制 | 1.85 | 3.66 | 1.85 | 3.75 |

首次连接、上传 FPGA 配置和启动板上程序共用时 17.87–19.48 秒。随后打开页面并等到显示「实板已连接」用时 75.89–182.53 ms。板内提速为 0.462 ms，但这组实验的板卡请求仍约 6 ms。

此前四区正式版与只优化第二层版也各上传 50 次，点击到显示的中位数为 20.25 和 20.95 ms。该次测试使用较早的回传方式。[早期网页测量](web_second_layer_only.csv) · [三条录音的实板复验](kws_recheck.txt)

### 相同 FPGA 配置下缩短主机请求

固定同一块 PYNQ-Z2、相同的研发版配置和一条持续的 SSH 连接，交替测量相同 25 张图。分别比较每张读取时钟与每次加载后读取一次，以及快速识别每隔 0.5 ms 或 0.2 ms 检查完成状态。也试了电脑侧的 TCP_NODELAY。八种组合各发送 100 次，全部得到 30,756 周期，同一张图在各组合中的十类分数逐项一致。[800 次板卡请求读数](board_request_profile.csv)

保持电脑侧的原有 TCP 设置时，结果如下，单位为毫秒。板上程序时间从接到请求行开始，到准备好输出分数结束。

| 板上处理方式 | 电脑请求中位数 | 电脑请求 P95 | ARM 等待中位数 | 板上程序中位数 |
|---|---:|---:|---:|---:|
| 每张读取时钟，间隔 0.5 ms | 5.349 | 6.921 | 1.909 | 3.793 |
| 加载后读取一次时钟，间隔 0.5 ms | 5.009 | 6.586 | 1.911 | 3.456 |
| 每张读取时钟，间隔 0.2 ms | 5.028 | 6.820 | 1.642 | 3.522 |
| 加载后读取一次时钟，间隔 0.2 ms | 4.725 | 6.008 | 1.639 | 3.178 |

固定 FPGA 时钟时，读取一次即可计算每张图的板内时间，配置变更后重新读取。两项调整合用，电脑请求中位数减少 0.624 ms。短间隔单独使用时，进程 CPU 时间约增加 0.13 ms，请求尾部改善较小。TCP_NODELAY 在不同组合中的收益方向不一致，保留原有设置。[板端运行程序](../../../demo/pynq_z2/demo_worker.py)

随后保持同一 FPGA 配置、网络权重和网页，交替启动原来的板端程序和调整后的程序。两种程序各通过 Edge 上传相同 25 张图四次，共 200 次。每张图的十类分数和 30,756 周期均一致。单位为毫秒。[200 次实际上传读数](board_worker_web_compare.csv)

| 阶段 | 调整前中位数 | 调整前 P95 | 调整后中位数 | 调整后 P95 |
|---|---:|---:|---:|---:|
| 点击到分类结果进入下一次绘制 | 14.65 | 17.40 | 12.75 | 15.71 |
| 电脑向板卡发送请求到收到分数 | 6.92 | 8.84 | 6.41 | 7.17 |
| ARM 等待 FPGA 完成 | 1.91 | 1.93 | 1.65 | 1.67 |

本次交替测量只更改板端程序，与前一节比较卷积实现的实验分别计数。网页总耗时中位数减少 1.90 ms，第 95 百分位减少 1.69 ms。更新后的板端程序继续跑完整的 10,000 张官方测试图，准确率仍为 55.43%，100,000 个分类分数与整数参考逐项一致。分数和各层周期也与先前实板读数相同。[更新后的完整测试集结果](board_worker_full.csv)

### 32 位图片写入

使用 AXI BRAM 控制器将 ARM 的 32 位写入直接送到原有 512 字节输入区。8×8 RGB 图片由 96 次两字节写入变为 48 次四字节写入。两种方式使用相同的 EPV32 固件、权重、30.30303 MHz 时钟和 26 字节回传。

用同一个 FPGA 配置测量两种方式。SSH 组在同一条连接内交替发送相同 25 张图，每种方式重复四遍。Edge 组使用同一配置和页面，交替启动两种板端程序，每种方式上传相同 25 张图四遍。下表单位为毫秒。[200 次 SSH 请求](axi_input_requests.csv) · [200 次 Edge 上传](axi_input_web.csv)

| 测量阶段 | 两字节写入中位数 | 两字节写入 P95 | 四字节写入中位数 | 四字节写入 P95 |
|---|---:|---:|---:|---:|
| SSH 组的 ARM 写入 | 0.918 | 0.970 | 0.322 | 0.386 |
| SSH 请求往返 | 4.441 | 5.936 | 3.818 | 5.353 |
| Edge 组的 ARM 写入 | 0.966 | 1.041 | 0.324 | 0.370 |
| Edge 组的电脑至板卡请求 | 4.979 | 6.696 | 5.680 | 6.168 |
| Edge 点击到结果进入绘制 | 11.300 | 15.005 | 11.150 | 15.000 |

两组测量的 400 次请求均为 30,756 周期，同图十类分数一致。32 位配置另跑完 CIFAR-10 官方 10,000 张测试图，正确 5,543 张。100,000 个分类分数与 Python 整数参考一致，逐图和逐层周期也与此前研发版相同。[完整测试集结果](axi_input_full.csv)

同一版源码构建的两字节与四字节配置分别使用 12,252 和 12,425 个 LUT、3,762 和 3,987 个寄存器。两者均使用 12.5 块 BRAM 和 20 个 DSP。四字节配置在 30.303 MHz 下建立与保持余量分别为 0.648 ns 和 0.017 ns。两字节配置从当前源码重建后得到新的布线结果，8 张图的 80 个分数均与参考一致。[两字节配置资源用量](axi_input_gpio_utilization_placed.rpt) · [两字节配置重建抽测](axi_input_gpio_rebuild_sample.csv) · [四字节配置布线时序](../../pynq_z2/cifar_joint_axi32_30mhz/timing_summary_routed.rpt) · [四字节配置资源用量](../../pynq_z2/cifar_joint_axi32_30mhz/utilization_placed.rpt)

本次测量的网页端到端收益较小。现场网页继续使用 8769，8770 用于验证四字节配置。[板卡与构建命令](../../../flow/pynq_z2/README.md#32-位图片写入实验)

### 启动反馈与浏览器分段

六次启动分段测量中，板端导入 Python 依赖耗时 8.76–9.10 秒。使用原 SSH 设置与启用压缩时，4 MB FPGA 配置传输的中位数分别为 2.435 和 2.411 秒，两组的耗时范围重叠。启动程序继续使用原设置。[六次启动读数](startup_parts.csv) · [Paramiko 压缩选项](https://docs.paramiko.org/en/stable/api/client.html#paramiko.client.SSHClient.connect)

新版先打开网页，页面显示「正在连接」，完成板卡连接与固件加载后开放推理。与归档版各测两次，网页载入由 17.72–22.65 秒变为 0.96–1.09 秒，实板就绪时间分别为 17.83–22.69 和 21.81–25.29 秒。四次均识别出鹿、返回十类分数和 30,756 周期。另测板卡地址无法连接时，网页载入用时 0.98 秒，随后显示「重连」。[启动与故障状态读数](startup_ux.csv)

同一块板上用 8769 研发版配置，在 Edge 将相同 25 张图各上传四次。同图的十类分数与周期一致。用点击事件时间和浏览器下一帧回调记录全过程，再分开记录请求、修改页面内容和等待下一帧。下表单位为毫秒。各项独立计算中位数和第 95 百分位。[100 次上传读数](web_interaction.csv) · [浏览器交互分段方法](https://web.dev/articles/optimize-inp)

| 阶段 | 中位数 | 第 95 百分位 |
|---|---:|---:|
| 点击到下一帧回调 | 12.40 | 25.11 |
| 浏览器发出请求到读完响应 | 10.85 | 21.42 |
| Flask 接到请求到准备返回结果 | 7.16 | 9.94 |
| 电脑向板卡发送请求到收到分数 | 6.19 | 7.18 |
| 更新分类结果和图表 | 0.20 | 0.31 |
| 更新完内容到下一帧回调 | 1.75 | 3.80 |

浏览器请求时间减去 Flask 内部时间后，中位数为 3.71 毫秒，第 95 百分位为 10.05 毫秒。这部分还包含浏览器处理响应和本机服务调度。尾部等待主要发生在浏览器读完响应之前。

用原 Werkzeug 服务和支持 HTTP 长连接的 Waitress 服务交替测量。两个服务共用同一个 Flask 应用和同一条 SSH 连接，各上传相同 25 张图四次。200 次的板内周期与同图十类分数均一致。浏览器请求中位数由 10.55 变为 8.85 ms，第 95 百分位为 14.33 和 14.37 ms。点击到下一帧回调的第 95 百分位为 18.20 和 17.81 ms。考虑到尾部收益较小，发布包继续使用 Werkzeug。[200 次 HTTP 服务对照](http_server_compare.csv) · [Waitress 连接处理](https://docs.pylonsproject.org/projects/waitress/en/stable/design.html)

### 重开演示与断线恢复

在本机复现到 Windows 允许第二个旧演示进程绑定原端口。更新后，同一配置再次启动时打开已有演示，另一配置使用同一端口时提示先关闭原启动窗口。四区版和联合训练版各重开五次。10 次中位数为 0.84 秒打开已有页面，1.21 秒完成鹿图推理。同一配置的识别分数、周期和首次结果一致。[10 次网页重开](warm_launch.csv) · [Windows 端口绑定说明](https://learn.microsoft.com/en-us/windows/win32/winsock/using-so-reuseaddr-and-so-exclusiveaddruse)

停掉板上的实验推理进程后，保留同一个电脑演示进程。再次打开网页使用 0.90 秒，重新连接并加载固件使用 19.50 秒（自再次启动时起算）。鹿图的两种推理方式均识别为鹿，十类分数相同，均为 30,756 周期。[推理进程恢复实测](worker_recovery.csv)

本次开发板软件重启后，前 120 秒内未能通过网线重新登录，之后 SSH 恢复。板端记录的系统启动耗时为 2 分 14 秒，其中内核约 41 秒、用户态约 93 秒。现场先给开发板上电，确认网页显示「实板已连接」后开始操作。重启板卡和仅重开浏览器属于两种不同的等待。[板端启动读数](board_boot.txt) · [PYNQ-Z2 网线启动说明](https://pynq.readthedocs.io/en/v3.1/getting_started/pynq_z2_setup.html)
