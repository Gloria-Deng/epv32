# 端侧神经网络加速芯片 · 四区池化实板对照

PYNQ-Z2 以相同核时钟依次运行两版固件。两版的裁剪、缩放、量化和两层卷积相同，均按原始顺序上传 CIFAR-10 官方测试集的全部 10,000 张图。四区版在 4×4×16 的第二层输出上，按左上、右上、左下、右下四个 2×2 区域分别取最大值，再将每区的 16 个通道依次送入分类层。分类层使用上板前固定的权重。

| 指标 | 原全图池化版 | 四区答辩版 | 变化 |
|---|---:|---:|---:|
| 正确张数和准确率 | 5,159 张（51.59%） | 5,354 张（53.54%） | +195 张，+1.95 个百分点 |
| 板内整网用时 | 44,381 周期（1.465 ms） | 44,720 周期（1.476 ms） | +339 周期，+11.19 µs |
| 池化与分类 | 471 周期 | 810 周期 | +339 周期 |
| 固件镜像 | 25,740 B | 26,360 B | +620 B |
| 静态存储（`.bss`） | 5,124 B | 5,316 B | +192 B |
| 可供栈使用 | 17,772 B | 16,964 B | −808 B |
| FPGA Block RAM Tile | 12.5 | 12.5 | 0 |

实测核时钟为 30.30303 MHz，两层卷积分别用 21,019、22,891 周期。两版各有 100,000 个实板分数与各自的 Python 整数结果逐项一致，四区版还复现了上板前固定的全部分数。两版均使用 12,099 个 LUT、3,761 个寄存器和 20 个 DSP。电脑请求时间中位数分别为 6.941 和 6.970 ms，第 95 百分位分别为 7.736 和 8.060 ms。

- 原全图池化版逐图结果（current_board.csv）
- 四区池化版逐图结果（quadrants_board.csv）
- 四区池化版板上 24 张内置图对照（quadrants_builtin.txt）
- 两版汇总（../cifar_quadrants.json）及固件分段大小（linked_sections.txt）
- 四区分类层参数（cifar8_quadrants.npz）及四区固件和 FPGA 报告（../../pynq_z2/cifar_quadrants_30mhz/）
- 重载原答辩固件后，8767 的上传图片复测（web_default_restored.txt）

板内计时覆盖两层卷积、池化和分类。电脑请求计时覆盖发送已预处理的像素至收到分数，首次连接单独进行。固件镜像为板卡加载的二进制字节数，静态存储另计 `.bss`。片上程序和数据存储合计 48 KiB，其中 512 B 用于上传。栈可用空间按链接后的 `.bss` 结束地址与上传区起始地址计算，已经计入段间对齐。

## 复跑四区版

在项目根目录用 PowerShell 执行下列命令。旧版现成的 8×8 卷积权重与四区分类层分别输入，同一套构建工具生成板卡配置。省略 `--quadrant-head` 可构建原全图池化版。

```powershell
$weights = '03_实验与结果/results/bench/cifar_live_20261202/cifar_retrained_int8.h'
$head = '03_实验与结果/results/bench/cifar_quadrants_20261203/cifar8_quadrants.npz'
$build = '../04_本机运行/PYNQ-Z2/cifar_quadrants_30mhz'
$boardFolder = 'epv32-cifar-live-quadrants-30mhz'
python 02_验证与工具/flow/pynq_z2/build.py --autotile --prepack-rgb --rowwise-conv2 --unroll-conv2 --live-image --clock-mhz 30 --cifar-weights $weights --quadrant-head $head --out $build
& './02_验证与工具/flow/pynq_z2/ssh_run.ps1' -Upload -AutoTile -LiveImage -ClockMHz 30 -LiveImageFolder $boardFolder -ArtifactDirectory $build -Sample (0..23)
$credentialPath = '../04_本机运行/本机配置/board-ssh.xml'
if (!(Test-Path -LiteralPath $credentialPath)) {
    $credentialPath = Join-Path $env:LOCALAPPDATA 'EPV32-PYNQ-Z2/board-ssh.xml'
}
$credential = Import-Clixml -LiteralPath $credentialPath
$dataRoot = $env:EPV32_DATA_ROOT
if (!$dataRoot) { $dataRoot = 'G:/我的云端硬盘/CIE高校/01_复现数据' }
$testData = Join-Path $dataRoot 'CIFAR-10/cifar10-test.parquet'
$env:EPV32_DEMO_USER = $credential.UserName
$env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
try {
    python 02_验证与工具/tools/eval_cifar_board.py $testData --clock-mhz 30 --live-image-folder $boardFolder --weights $weights --quadrant-head $head --output "$build/quadrants_board.csv"
} finally {
    Remove-Item Env:EPV32_DEMO_PASSWORD -ErrorAction SilentlyContinue
}
```
