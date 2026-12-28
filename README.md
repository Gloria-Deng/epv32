[English](README.md) · [简体中文](README_zh.md)

# EPV32 · A RISC-V processor for edge inference

Wuhan University · University track finals, National RISC-V Innovation and Application Competition

EPV32 runs image classification and keyword recognition on a five-stage RV32IM + Zicsr core on the PYNQ-Z2. Both tasks share 48 KiB of on-chip memory and switch without reloading firmware. The design asks **how many output positions can use each weight load?** On the same hardware with the same weights, rescheduling convolution reduced mean cycles per image from 33,496.92 to 13,332.60 in 8×8 quick mode. All ten integer scores remained identical.

[Design report](技术文档/参赛项目设计报告.pdf) · [Word source](技术文档/参赛项目设计报告.docx) · [Demo video](演示视频/端侧神经网络加速芯片_演示视频.mp4) · [Slides](答辩材料/答辩PPT.pptx) · [Talk script](答辩材料/讲稿.md) · [Engineering files](相关证明材料/README.md)

## 1　System architecture and task switching

```mermaid
flowchart TB
  A["Host · crop and resize images / extract audio features"] --> B["PYNQ-Z2 · ARM processor"]
  B -->|"AXI · input and task ID"| C["Host interface and control registers"]
  subgraph PL["FPGA · EPV32 SoC"]
    C --> D["Resident firmware · select model"]
    D --> E["RV32IM + Zicsr · scalar pipeline"]
    E --> F["EPV · INT8 vector unit"]
    E <--> G["48 KiB · code, weights and workspace"]
    G --> H["36 × 16 B · weight buffer"] --> F
    F --> I["Class scores and cycles"]
  end
  I -->|"Completion ID"| B
  B --> J["Host displays result"]
```

The host prepares inputs. The ARM writes the input and updates the request ID. Firmware detects a new ID, dispatches the selected image or speech model and copies the request ID to the completion register. The ARM polls that register before reading results. In the road demo, the host locates vehicles and the FPGA classifies the crops.

[Board top](相关证明材料/01_设计源码/板级设计/epv32_pynq_top.v) · [Task dispatch](相关证明材料/01_设计源码/基准程序/resident_inference.c) · [Memory layout](相关证明材料/01_设计源码/固件运行库/epv32_resident.ld)

## 2　Pipeline and fixed-point arithmetic

```mermaid
flowchart TB
  A["IF · fetch"] --> B["ID · decode"] --> C["EX · execute"] --> D["MEM · memory"] --> E["WB · writeback"]
  C --> S["Integer ALU, branches, multiply/divide"]
  C --> V["EPV · 20 custom instructions"]
  V <--> R["20 × 128 bit · vector registers"]
  V --> M["VMAC4S · 4 INT32 accumulators"]
  M --> Q["VREQ4.RELU · scale, round, activate"]
  Q --> O["4 × INT8"] --> R
```

The scalar pipeline handles addressing, loops and branches. Multi-cycle multiply/divide and EPV operations share the execute-stage stall control. Six transfer and configuration instructions and fourteen compute instructions use the same vector register file.

1. **Accumulate.** `VMAC4S` uses four signed INT8 inputs and sixteen weights to form four dot products. Each output channel computes `acc[c] += Σ x[k] × w[c,k]` for `k = 0…3`.
2. **Requantize.** `VREQ4.RELU` applies a per-channel fixed-point multiplier, rounded shifts and ReLU, then packs four bytes. In one recorded writeback, channel 2 went from 4,995 to 2,880 and then to 45. ReLU clamped channel 0 to zero.

[Pipeline](相关证明材料/01_设计源码/处理器RTL/epv32_core.v) · [Encodings](相关证明材料/01_设计源码/处理器RTL/epv32_defs.vh) · [Vector unit](相关证明材料/01_设计源码/处理器RTL/epv32_epv.v) · [Writeback records](相关证明材料/03_实验与结果/图表与数据表格/finals__hardware__encoding_vreq4_relu_records.csv)

## 3　How AutoTile reduces weight traffic

```mermaid
flowchart TB
  A["INT8 model and quantization parameters"] --> B["Parse shapes, kernels and strides"]
  B --> C["Enumerate tiles, loop orders and layouts"]
  C --> D{"Register allocation feasible?"}
  D -->|"No · try another tile"| C
  D -->|"Yes"| E["Estimate traffic and operation counts"]
  E --> F["Generate bare-metal C with EPV calls"]
  F --> G["Check integer results, then compare board cycles and code size"]
```

**Layer 1 splits a 6×6 output into two 6×3 strips.** Zero padding packs each RGB pixel into four bytes. For four output channels at a time, v0–v17 hold 18 spatial accumulators, v18 holds weights and v19 holds scales. Each strip needs nine loads per output group. Weight loads fall from `18 × 4 × 9 = 648` to `2 × 4 × 9 = 72`.

**Layer 2 finishes one weight group before switching.** The 36-entry buffer holds one group. A 4×4 tile uses each weight across all 16 positions before moving on. The table shows one pass on ship image 01 before layer 1 was optimized.

| Layer 2 schedule | Loads | Hits | Layer 2 cycles | Image cycles |
| --- | ---: | ---: | ---: | ---: |
| Alternating groups | 1,152 | 0 | 14,062 | 27,838 |
| 4×2 | 288 | 144 | 5,804 | 19,595 |
| 4×4 | 144 | 0 | 4,925 | 18,720 |

The 4×4 tile has zero hits but issues 144 fewer requests than 4×2. Optimizing layer 1 brings the same image to **11,081 cycles**. Unrolling 16 times instead of four saved just 10 cycles at a cost of 888 extra bytes, so the firmware keeps four-way unrolling.

[Search](相关证明材料/02_验证与工具/编译器AutoTile/search.py) · [Register allocation](相关证明材料/02_验证与工具/编译器AutoTile/regalloc.py) · [Code generation](相关证明材料/02_验证与工具/编译器AutoTile/codegen.py) · [Layer experiments](相关证明材料/03_实验与结果/说明与报告/finals__conv1__README.md)

## 4　Image classification and keyword recognition

```mermaid
flowchart TB
  A["8×8 RGB"] --> B["Two convolutions → pooling → ten scores"]
  B --> C{"Top-two margin ≤ threshold?"}
  C -->|"Yes"| D["Run a mirrored image and add scores by class"] --> E["Select highest score"]
  C -->|"No"| E
  F["32×16 audio features"] --> G["1D convolution"] --> H["Depthwise + pointwise convolution, twice"]
  H --> I["Temporal average pooling → fully connected layer"] --> J["12 scores"]
```

**Images.** Quick mode uses a threshold of 2 and balanced mode uses 8. Only low-margin inputs get a second pass. Balanced mode ran 3,354 more mirrored passes and classified 60 more images correctly. The standard upload demo uses a single 12×12 pass. The tiling comparison below uses 8×8 inputs.

**Speech.** The host produces 32 frames with 16 features each. Depthwise convolutions model changes over time within each channel. Pointwise convolutions mix channels. Outputs cover ten keywords, silence and unknown speech. Continuous audio also needs a trigger to decide when to report a keyword.

[Speech inference](相关证明材料/01_设计源码/语音程序/kws_runtime.c) · [Stream trigger](相关证明材料/01_设计源码/语音程序/kws_trigger.c) · [Clip results](相关证明材料/03_实验与结果/图表与数据表格/finals__experience__speech__test-4890-board.csv)

## 5　Board measurements and scope

PYNQ-Z2 at 30.303 MHz, official CIFAR-10 test split. Each mode covers 10,000 images. Mean cycles include the margin check and any mirrored passes. All three programs use identical hardware and weights.

| Mode | Original | Layer 2 only | Both layers | Reduction | Mirrors | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Quick](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__comparison.csv) | 33,496.92 | 22,572.65 | 13,332.60 | 60.20% | 1,981 | 58.48% |
| [Balanced](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__comparison_balanced.csv) | 43,085.00 | 29,102.55 | 17,151.80 | 60.19% | 5,335 | 59.08% |

- **Numerical agreement.** Comparing first-pass and final scores gives `2 × 10,000 × 2 × 10 = 400,000` integers. Every score matched across the original and optimized programs.
- **Speech.** The model classified 3,668 of 4,890 isolated Speech Commands v0.02 clips correctly (75.01%). It detected 68 of 192 target words in continuous speech. The two tests use different inputs and scoring rules.
- **User latency.** Across [96 paired trials](相关证明材料/03_实验与结果/说明与报告/finals__experience__README.md), median click-to-first-repaint time fell from 26.9 to 25.6 ms. In 34 pairs it increased. Decoding, transfer and display also contribute to latency.
- **FPGA implementation.** The [12×12 resident build](相关证明材料/03_实验与结果/图表与数据表格/finals__hardware__resource_timing.csv) uses 14,787 LUTs, 5,702 FFs, 13 BRAMs and 20 DSPs. Setup and hold slack are 1.366 ns and 0.027 ns under a 33 ns constraint.

## 6　Source files and reproduction

[Design sources](相关证明材料/01_设计源码) · [Verification and tools](相关证明材料/02_验证与工具) · [Experiments](相关证明材料/03_实验与结果) · [Data and references](相关证明材料/04_数据与参考) · [Licenses and sources](相关证明材料/04_数据与参考/许可证与来源)

The per-image files contain multiple datasets. For the table above, use the first 10,000 data rows in each file. Join on `index` and compare `cycles`, `passes`, `s0…s9` and `f0…f9`.

- [Quick original](相关证明材料/03_实验与结果/图表与数据表格/finals__board8_row.csv) → [Quick optimized](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__board8_final.csv)
- [Balanced original](相关证明材料/03_实验与结果/图表与数据表格/finals__board8_row_balanced.csv) → [Balanced optimized](相关证明材料/03_实验与结果/图表与数据表格/finals__conv1__board8_final_balanced.csv)

Use the [path map](相关证明材料/目录映射.tsv) to locate files referenced by earlier experiments. Full datasets and prepared input archives must be supplied separately. Run this Python 3 command from the repository root to list experiment groups. See the [data notes](相关证明材料/04_数据与参考/数据说明) for required inputs.

```powershell
cd 相关证明材料
python -X utf8 04_数据与参考/数据恢复工具/恢复复现数据.py --list
```

