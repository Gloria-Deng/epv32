# EPV32 图像与语音实板版

PYNQ-Z2 在 CIFAR-10 官方测试集认对 **5,699 / 10,000 张（56.99%）**，在 Speech Commands v0.02 认对 **3,668 / 4,890 条（75.01%）**。图像每张用 28,319 周期（30.303 MHz，0.935 ms），语音每条用 147,319 周期（25 MHz，5.893 ms）。两套完整测试共核对 158,680 个分类分数，与各自的 Python 整数参考逐项一致。[图像逐张结果](mean_full.csv) · [语音逐条结果](kws_generated_full.txt) · [语音校对结果](kws_generated_verified.json)

## 图像与语音的实现

- 图像卷积在构建时选用逐像素、成对复用权重或成对复用权重和输入。成对实现使用两个输入寄存器、一个权重寄存器和四个累加寄存器。对固定权重的 8×8 图像，逐像素、成对复用权重、同时复用输入分别用 44,762、30,756 和 26,233 周期。12×12 权重的自动选择实板核对 100 张图，板内用时为 99,789 周期。[自动选择](../../../tools/autotile/search.py) · [8×8 固定权重对照](../cifar_sliding_20261204/README.md) · [12×12 结果](auto12.csv)
- 四区分类器分别保留每区最大值和均值。两个训练起点的整数验证集分别增加 47、45 张。选定的权重在正式测试集净增 156 张，池化与分类额外使用 640 B 权重。[训练对比和模型](../cifar_mean_20261204/README.md)
- 语音的两层逐通道卷积各用 4,832 和 4,961 周期。AutoTile 把每四个通道的系数放在四行对角位置，用 VMAC4 独立累加，并让每组系数和缩放比例在时间循环外装入寄存器。与同权重、同时钟的手写实现相比，整网从 228,691 降到 147,319 周期，减少 35.58%。[生成器](../../../tools/autotile/kws.py) · [原实板结果](../kws/wuzhen_50487971_pool2/board_eval.json)
- ARM 以 32 位写入图片区，再写入请求编号。EPV32 循环等候请求，在结果区写入三个阶段的周期与十类分数，最后发布完成编号。计算期间输入区归 EPV32 使用，主机在收到当前编号后才提交下一张。已有逐层对照从网页选项进入。[电路](../../../rtl/board/epv32_pynq_top.v) · [固件](../../../sw/bench/board_demo.c) · [板上调用](../../../flow/pynq_z2/run_epv32.py)

## FPGA 与固件占用

图像配置使用 12,581 个 LUT、4,081 个寄存器、13 个块 RAM 单元、20 个 DSP。布线后建立裕量为 2.050 ns，保持裕量为 0.044 ns。固件 27,604 B，静态数据 5,572 B，图片预留区 512 B，剩余 15,460 B 可作栈空间。连续输入存储占用增加半个块 RAM 单元。[图像布局](../../pynq_z2/cifar_mean_continuous_30mhz/utilization_placed.rpt) · [图像时序](../../pynq_z2/cifar_mean_continuous_30mhz/timing_summary_routed.rpt) · [语音布局](../../pynq_z2/kws_generated_25mhz/utilization_placed.rpt) · [语音时序](../../pynq_z2/kws_generated_25mhz/timing_summary_routed.rpt)

## 从源代码构建与运行

在项目根目录使用 Python、RISC-V GCC 16.1.0 和 Vivado 2026.1。PYNQ-Z2 定义和板卡登录信息的设置见[首次连接](../../../flow/pynq_z2/README.md#首次连接)。

```powershell
$out = 'E:/codexproject/epv32_final_build'
$boards = 'E:/pynq-board-files'
$test = 'E:/datasets/cifar10-test.parquet'
& ./tools/reproduce_cifar_board.ps1 -Stage Build -Variant mean_continuous -BoardFiles $boards -Jobs 1 -OutputDirectory $out
& ./tools/reproduce_cifar_board.ps1 -Stage Sample -Variant mean_continuous -Dataset $test -OutputDirectory $out

python tools/train_kws.py export --bundle results/bench/kws/wuzhen_50487971_pool2 --out "$out/kws_weights"
python flow/pynq_z2/build.py --kws "$out/kws_weights" --clock-mhz 25 --board-files $boards --jobs 1 --out "$out/kws"
$wavs = @(Get-Item 'results/bench/kws/samples/wavs/down/004ae714_nohash_0.wav', `
                   'results/bench/kws/samples/wavs/yes/004ae714_nohash_0.wav' | ForEach-Object FullName)
& ./flow/pynq_z2/ssh_run.ps1 -Upload -ClockMHz 25 -KwsWav $wavs -ArtifactDirectory "$out/kws"
```

直接加载随包的图像配置可双击 [open_continuous_demo.cmd](../../../demo/pynq_z2/open_continuous_demo.cmd)。快速模式连续上传不同图片时，页面随分类结果显示图片编号。勾选逐层对照可核对标量 C、手写 EPV、软件模拟和 AutoTile。
