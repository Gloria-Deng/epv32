<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# EPV32 — 面向 INT8 推理的 RISC-V SoC

构建 EPV32 的初衷，是验证一套精简指令扩展能为 INT8 卷积带来多大的加速效果。处理器核心是采用 SystemVerilog 编写的五级按序 RV32IM + Zicsr 流水线设计。其 EPV 单元新增了 18 条指令，用于分块加载（tile load）、数值广播、点积计算与结果累加。这些指令位于 RISC-V 自定义操作码空间，因此同一颗 SoC 也可以直接运行纯 C 参考实现。

## PYNQ-Z2 部署

12 月 4 日构建版本在 PYNQ-Z2 上完成了 CIFAR-10 图像分类与 Speech Commands v0.02 关键词识别部署。

| 工作负载 | 正确预测数 | FPGA 中位推理耗时 |
| --- | ---: | ---: |
| CIFAR-10 官方测试集 | 5,699 / 10,000（56.99%） | 0.935 ms/张 |
| Speech Commands v0.02 12 类关键词测试集 | 3,668 / 4,890（75.01%） | 5.893 ms/条 |

全部 158,680 个类别得分均与整数软件参考实现逐位一致。图像演示程序支持连续上传图片，并在每条结果中显示图像编号。详见 [开发板配置](flow/pynq_z2/README.md#首次连接)、[Windows 演示启动脚本](demo/pynq_z2/open_continuous_demo.cmd) 以及 [实测数据与构建说明](results/bench/engineering_final_20261204/README.md)。

## 同一核心上的性能对比

| 工作负载 | 纯 C 实现 | EPV 实现 | 按周期数加速比 |
| --- | ---: | ---: | ---: |
| [INT8 卷积](results/bench/nn_bench.json) | 361,967 周期 | 23,005 周期 | 15.73× |
| [三层 INT8 网络](results/bench/nn_net.json) | 2,172,053 周期 | 109,569 周期 | 19.82× |

在 Verilator 仿真中，卷积与三层网络运行结果均与 C 参考实现逐位一致；三层网络统计覆盖三个输入样本。新增数据通路使 Yosys 综合的核心单元数从 1,180 增至 2,671。[综合摘要](results/synth/summary.json)

项目还编写了 Python 指令集模拟器，并将其退休轨迹（retire trace）与 RTL 逐条指令比对。已保存的比对结果涵盖 42 项 RV32I、8 项 RV32M 与 16 项机器模式测试，零差异通过。[比对结果](results/isco/)

## 快速体验

指令集模拟器仅需 Python 3 及其标准库即可运行：

```sh
python tb/golden/epv_iss.py
```

如需在 RTL 上运行卷积基准，请在 Windows 下使用 MSYS2 Shell、Verilator 5 以及裸机 `riscv64-unknown-elf` GNU 工具链。如果 MSYS2 未安装在 `E:/msys64`，请先修改 [`flow/build_sim.sh`](flow/build_sim.sh) 与 [`flow/rt.py`](flow/rt.py) 中的路径。

```sh
bash flow/build_sim.sh
python flow/rt.py bench sw/bench/nn_bench.c --tag example --no-trace
```

## 目录导览

- [`rtl/`](rtl/) 包含处理器核、EPV 数据通路与 SoC 顶层。
- [`sw/`](sw/) 包含裸机运行时与 C 基准程序。
- [`tb/`](tb/) 包含 Verilator 仿真测试平台与 Python 指令集模拟器。
- [`flow/`](flow/) 包含构建与仿真脚本；[`results/`](results/) 保存实测记录。

项目代码采用 [MIT 许可证](LICENSE)。[第三方许可证](refs/THIRD_PARTY_LICENSES/)
