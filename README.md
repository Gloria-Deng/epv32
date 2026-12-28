<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# EPV32 — RISC-V SoC for INT8 inference

## University competition finals

The Wuhan University team ran image classification and keyword recognition on a PYNQ-Z2. The finals design uses [20 EPV instructions](相关证明材料/01_设计源码/处理器RTL/epv32_defs.vh) and the [AutoTile compiler](相关证明材料/02_验证与工具/编译器AutoTile). The original project remains in the top-level `rtl/`, `sw/`, and related directories.

[Design report (PDF)](技术文档/参赛项目设计报告.pdf) · [Word source](技术文档/参赛项目设计报告.docx) · [Demo video](演示视频/端侧神经网络加速芯片_演示视频.mp4) · [Slides](答辩材料/答辩PPT.pptx) · [Talk script](答辩材料/讲稿.md) · [Supporting files](相关证明材料/README.md)

The team changed the tiling of both convolution layers and the memory layout of mirrored images. Each mode ran on the same 10,000 CIFAR-10 images with the hardware held constant. The number of correct predictions stayed the same within each mode.

| Mode and board results | Original mean cycles/image | Optimized mean cycles/image | Reduction | Correct predictions |
| --- | ---: | ---: | ---: | ---: |
| [Quick](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__comparison.csv) | 33,496.92 | 13,332.60 | 60.20% | 5,848 / 10,000 |
| [Balanced](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__comparison_balanced.csv) | 43,085.00 | 17,151.80 | 60.19% | 5,908 / 10,000 |

See the [experiment notes](相关证明材料/03_实验与结果/说明与报告/finals__conv1__README.md) for the weight reuse analysis and the [path map](相关证明材料/目录映射.tsv) for renamed files. The full datasets and prepared input archives are distributed separately. See the [data notes](相关证明材料/04_数据与参考/数据说明) and [recovery tools](相关证明材料/04_数据与参考/数据恢复工具).

## Original project · December 4 build

I built EPV32 to see what a small instruction extension could do for INT8 convolution. The core is a five-stage, in-order RV32IM + Zicsr design in SystemVerilog. Its EPV unit adds 18 instructions for loading tiles, broadcasting values, computing dot products, and accumulating results. They use the RISC-V custom opcode space, so the same SoC can also run the plain C implementation.

## PYNQ-Z2 deployment

The December 4 build runs CIFAR-10 image classification and Speech Commands v0.02 keyword recognition on the PYNQ-Z2.

| Workload | Correct predictions | Median FPGA inference time |
| --- | ---: | ---: |
| CIFAR-10 official test split | 5,699 / 10,000 (56.99%) | 0.935 ms/image |
| Speech Commands v0.02 test split for the 12-class keyword task | 3,668 / 4,890 (75.01%) | 5.893 ms/clip |

All 158,680 class scores matched the integer software reference. The image demo accepts successive uploads and displays the image number with each result. See the [board setup](flow/pynq_z2/README.md#首次连接), [Windows demo launcher](demo/pynq_z2/open_continuous_demo.cmd), and [measurements and build instructions](results/bench/engineering_final_20261204/README.md).

## What changed on the same core

| Workload | C implementation | EPV implementation | Speedup by cycle count |
| --- | ---: | ---: | ---: |
| [INT8 convolution](results/bench/nn_bench.json) | 361,967 cycles | 23,005 cycles | 15.73× |
| [Three-layer INT8 network](results/bench/nn_net.json) | 2,172,053 cycles | 109,569 cycles | 19.82× |

The convolution and network runs matched the C reference bit for bit in Verilator. The network result covers three input samples. The added datapath raises the Yosys core cell count from 1,180 to 2,671. [Synthesis summary](results/synth/summary.json)

I also wrote a Python instruction-set simulator and compared its retire trace against the RTL, one instruction at a time. The saved comparisons cover 42 RV32I, 8 RV32M, and 16 machine-mode tests, with zero divergences. [Comparison results](results/isco/)

## Try it

The instruction-set simulator runs with Python 3 and its standard library:

```sh
python tb/golden/epv_iss.py
```

To run the convolution on the RTL, use Windows with an MSYS2 shell, Verilator 5, and the bare-metal `riscv64-unknown-elf` GNU toolchain. If MSYS2 is installed somewhere other than `E:/msys64`, update the paths in [`flow/build_sim.sh`](flow/build_sim.sh) and [`flow/rt.py`](flow/rt.py) first.

```sh
bash flow/build_sim.sh
python flow/rt.py bench sw/bench/nn_bench.c --tag example --no-trace
```

## Where to look

- [`rtl/`](rtl/) contains the core, EPV datapath, and SoC top.
- [`sw/`](sw/) contains the bare-metal runtime and C benchmarks.
- [`tb/`](tb/) contains the Verilator harness and Python instruction-set simulator.
- [`flow/`](flow/) contains the build and simulation scripts. [`results/`](results/) holds the saved measurements.

Project code is [MIT licensed](LICENSE). [Third-party licenses](refs/THIRD_PARTY_LICENSES/)
