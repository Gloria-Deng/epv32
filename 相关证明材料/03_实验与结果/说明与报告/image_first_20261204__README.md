# 10×10 图像首层卷积

在常驻固件的板级 RTL 仿真中，首层每遍由 **19,848 降到 14,324 周期（27.83%）**，第二层都是 18,769 周期，池化与分类都是 2,628 周期。单遍请求少 5,524 周期，触发镜像的请求少 11,048 周期。两版使用同一组权重、四区分类和镜像阈值 8。

两版都跑完 10,000 张 CIFAR-10 官方测试图，与独立整数参考逐张核对首遍十个分数、最高两类的分差、镜像次数和最终十个分数。两版均认对 **6,136 / 10,000**，4,679 张触发镜像。常驻推理逐图周期（rtl_request_cycles.csv）

| 常驻请求 | 改动前 | 改动后 |
|---|---:|---:|
| 单遍中位数 | 41,677 周期 | 36,153 周期 |
| 双遍中位数 | 84,656 周期 | 73,608 周期 |
| 第 95 百分位 | 84,660 周期 | 73,612 周期 |
| 全部请求平均 | 61,786.64 周期 | 53,677.96 周期 |
| 按 30.303 MHz 换算 | 2.0390 ms | 1.7714 ms |

## 卷积实现

10×10 RGB 首层输出 8×8×16。原循环每次算两个相邻位置、八个输出通道。现循环每次算四个相邻位置、四个输出通道，让每组权重供四个位置共用。三个卷积行各读六个相邻的 RGB 字，用现有 `VMAC4S` 直接执行乘加。每遍首层从装入 1,152 组权重减为 576 组。偏置装入后复制给同组四个累加寄存器。每个位置继续使用原有的逐通道缩放、舍入与 ReLU。AutoTile 生成代码（../../../../02_验证与工具/tools/autotile/codegen.py） · PULP-NN 相邻输出复用研究（https://pmc.ncbi.nlm.nih.gov/articles/PMC6939244/）

生成的第二层代码、各层权重、首层输入和编译参数与对照一致。8×8 固件、单条语音固件及连续语音固件逐字节一致。常驻固件从 20,960 增至 21,000 字节，可用栈从 21,588 降至 21,548 字节。

## 重建与复测

从项目源代码根目录运行。数据文件使用可供 `02_验证与工具/tools/eval_cifar_flip.py` 读取的 CIFAR-10 官方测试集 Parquet。命令中的路径对应本机。

```powershell
$work = 'E:/codexproject/epv32_image_first_20261204'
$cifar = 'E:/codexproject/epv32_completion_20261204/cifar10-test.parquet'
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -Image10Kernel wide -Image10BalancedMargin 8 -OutputDirectory "$work/control"
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -Image10BalancedMargin 8 -OutputDirectory "$work/after"
& ./03_实验与结果/results/bench/image_first_20261204/replay_rtl.ps1 -Work $work -Dataset $cifar
```

`-Image10Kernel wide` 选择原首层与相同的 VMAC4S 第二层，生成的 `resident.bin` 和 `image10.bin` 与改动前构建逐字节一致。默认 `auto` 在启用 VMAC4S 时选择四位置首层。对照与优化版的常驻固件分别在 `control/shared/resident.bin` 和 `after/shared/resident.bin`。

独立固件的 24 张内置图全部通过逐层对照。首层从 19,847 降到 14,320 周期，第二层都是 18,646 周期，池化与分类都是 2,638 周期。内置图逐张结果（rtl_builtin.csv）

实板可复用 现用 30.303 MHz FPGA 配置（../../pynq_z2/resident_30mhz/），按首次连接说明（../../../../02_验证与工具/flow/pynq_z2/README.md#首次连接）配置。以下命令将同一份 FPGA 配置放入两个固件目录，再运行两版逐层对照和全量评测。

```powershell
$overlay = Get-Item ./03_实验与结果/results/pynq_z2/resident_30mhz/epv32_pynq.bit,./03_实验与结果/results/pynq_z2/resident_30mhz/epv32_pynq.hwh
foreach ($variant in 'control','after') {
    $shared = "$work/$variant/shared"
    Copy-Item -LiteralPath $overlay.FullName -Destination $shared
    python -B 02_验证与工具/tools/measure_image_kernels.py --overlay-dir $shared --output "$work/${variant}_board_layers.csv"
    python -B 02_验证与工具/tools/eval_cifar_flip.py $cifar --board --shared --verify --firmware balanced `
        --model-dir 03_实验与结果/results/bench/cifar10x10_20261204 --overlay-dir $shared `
        --margin 8 --request-batch 16 --output "$work/${variant}_board_full.csv"
}
```
