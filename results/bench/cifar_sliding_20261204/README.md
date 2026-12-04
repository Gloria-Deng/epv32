# 滑动窗口卷积实板验收

2026 年 12 月 4 日，同一块 PYNQ-Z2、同一组 8×8 四区联合训练权重、同一核时钟 30.30303 MHz。两版均逐张运行 CIFAR-10 官方测试集，输入顺序一致。每张图的十类分数在两版之间、在各版与 Python 整数计算之间都逐项相同。

| 指标 | 相邻像素共用权重（improved） | 权重和输入都复用（sliding） |
|---|---:|---:|
| 识别正确 | 5,543 / 10,000 | 5,543 / 10,000 |
| 第一层卷积 | 13,752 周期 | 11,351 周期 |
| 第二层卷积 | 16,192 周期 | 14,072 周期 |
| 池化与分类 | 812 周期 | 810 周期 |
| 板内整网 | 30,756 周期，1.015 ms | **26,233 周期，0.866 ms** |
| 固件 | 26,444 B | 26,756 B |
| 可供栈使用 | 16,876 B | 16,564 B |

每张图节省 **4,523 周期（14.71%）**。芯片仍使用 48 KiB 片上存储。新版布线后使用 12,252 个 LUT、3,762 个寄存器、12.5 个块 RAM 单元和 20 个 DSP，建立时间裕量为 1.231 ns，保持时间裕量为 0.041 ns。[本次原版逐图结果](improved.csv) · [本次新版逐图结果](sliding.csv) · [布线时序](../../pynq_z2/cifar_sliding_30mhz/timing_summary_routed.rpt) · [资源占用](../../pynq_z2/cifar_sliding_30mhz/utilization_placed.rpt)

## 省下的计算在哪里

计算同一行两个相邻输出时，两个三列窗口分别需要 A、B、C 和 B、C、D。原版已经让两个输出共用同一组权重。新版在处理这一行、这一组输入通道时，将 A 和 B 读入两个向量寄存器。算完第一列后保留 B 并读入 C，再保留 C 并读入 D。原来的六次输入读取与广播变成四次，寄存器仍为八个。现有 EPV 指令、分类权重和输出布局均可直接使用。[卷积代码生成](../../../tools/autotile/codegen.py)

另用 24 张内置图比较标量 C、手写 EPV、软件模拟和新版 AutoTile，全部中间结果与十类分数一致。这 24 张上，新版相对同板标量 C 的整网加速比中位数为 **57.86 倍**。从当前 RTL 重新编译的 Verilator 板级仿真也通过了同一批 24 张图的比较。[内置图实板输出](builtin_board.txt) · [板级仿真输出](rtl_24.txt) · [板级比较程序](../../../tb/pynq_cifar_compare.v)

## 重建与运行

从新的源码目录用 Vivado 2026.1 和 RISC-V GCC 16.1.0 重建后，生成的 26,756 字节固件与随包固件逐字节一致。重新加载这次生成的 FPGA 配置，抽取 8 张，80 个分类分数全部对齐，每张仍为 26,233 周期。[独立重建实板结果](independent_sample.csv)

在项目源库根目录运行。下面的测试集路径对应本机，其他电脑可将 `$test` 指向自己的 CIFAR-10 测试文件。板卡连接设置见 [PYNQ-Z2 运行说明](../../../flow/pynq_z2/README.md)。

```powershell
$runner = './tools/reproduce_cifar_board.ps1'
$test = 'G:/我的云端硬盘/CIE高校/01_复现数据/CIFAR-10/cifar10-test.parquet'
$work = 'E:/codexproject/epv32_sliding'

# 用工程内可直接加载的配置识别八张图
& $runner -Stage Sample -Variant sliding -Dataset $test -OutputDirectory $work

# 从源码生成固件与 FPGA 配置，使用这次新构建的文件运行全部测试图
& $runner -Stage Build -Variant sliding -Jobs 1 -OutputDirectory $work
& $runner -Stage Full -Variant sliding -Dataset $test -OutputDirectory $work -OverlayRoot "$work/overlays"
```

构建器参数为 `--paired-conv1 --paired-conv2 --sliding-window`。省略 `--sliding-window` 可重建双像素共用权重的对照。在同一输出目录分别运行 `Full -Variant improved` 和 `Full -Variant sliding`，即可直接得到两版比较。全图池化的 8×8 和 12×12 模型也可使用这套卷积，分别在主机上逐字节核对了 24 张和 2 张内置图的两层卷积输出。[工程内 FPGA 配置与固件](../../pynq_z2/cifar_sliding_30mhz/) · [构建入口](../../../flow/pynq_z2/build.py) · [实板复测入口](../../../tools/reproduce_cifar_board.ps1)
