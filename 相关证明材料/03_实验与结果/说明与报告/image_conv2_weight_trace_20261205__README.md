# 第二层卷积权重访存追踪（2026-12-05）

同一输入（`image10.mem`，10×10 官方单张）、同一份正式权重（`cifar10x10_20261204/cifar_int8.h`）下，用现有 Icarus 计数程序加权重逐读追踪复跑第二层卷积，并让 AutoTile 生成器重出权重打包模型。回答第 7 天的三个问题：哪些权重跨相邻输出块重复读取、真正可省的是读取还是等待、有哪些可行的循环次序及其代价。

## 实测（Icarus 13，`HOST_FEATURES=4`、`MEM_SYNC=1`、`-DEPV_ENABLE_VREQ4_RELU`）

| 固件 | 第二层周期 | 权重字 | 权重 LVB | 其他 LVB | VMAC4S | 激活标量读 | conv2 代码 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fused_unpaired（未配对 chunk） | 15,678 | 3,456 | 864 | 28 | 5,184 | 1,920 | 708 B |
| current（配对 chunk，现用） | 15,438 | 3,456 | 864 | 28 | 5,184 | 1,920 | 1,076 B |

- 实板 `epv_rd_cycle` 口径 15,405 与仿真宿主窗口 15,438 相差 33 周期，计数逐项一致。
- 等待全部来自 LVB：`vector_busy=4,460 = 892×5`，其中权重 864 次 → 4,320 周期（96.9%），bias/multiplier 28 次 → 140 周期。`VMAC4_busy=0`，第二层是**取数受限，不是计算受限**。
- 现核在 EPV 忙时冻结取指/EX/MEM（`epv32_core.v` 的 idex_is_epv && epv_busy），软件预取或 LVB/VMAC 重叠在当前 RTL 上不可行。
- 逐读 CSV：`sim/<固件>/weight_reads.csv`（3,456 行，含周期、PC、地址）与 `activation_reads.csv`（1,920 行）。

## 哪些权重跨输出块重复读取

- 权重打包共 2,304 B = 576 个 32 位字 = 144 个 16 字节向量（4 个输出通道组 × 9 tap × 4 输入 chunk）。
- 现核把 6×6 输出切成 6 个 3×2 tile（y∈{0,3}，x∈{0,2,4}），循环序为 `oc组 → tile → q → tap → 像素`。每个 (oc组, q, tap) 向量在 6 个 tile 各读一次：**全部权重都重复，模式 = 每个 tile 重读整张权重表**。
- 实测逐读地址统计：576 个唯一地址，每个恰好 6 次（`repeat histogram=[6]`），`word_in_vector==0` 共 864 次 = 864 次 LVB。去重后权重只有 144 次 LVB（576 字）。
- 12×12 同族更大：现核第二层 6,336 字 = 1,584 次 LVB，等待 7,920/8,160 周期（`rtl_instruction_counts.txt`）。

## 循环次序候选与代价

唯一能把权重读到一次的软件次序是 `oc组 → q → tap → tile → 像素`（权重固定）：

| 项 | 现核 | 权重固定候选 |
| --- | ---: | ---: |
| 权重 LVB | 864 | 144（省 720 次） |
| 权重等待上限 | 4,320 | −3,600 周期 |
| 激活标量读 | 1,920 | ≥20,736（+18,816） |
| 净上限 | — | **−15,216 周期（否决）** |

否决原因：激活标量每 (像素, tap, chunk) 都要重取，激活读的代价是权重等待节省的 5 倍以上。更根本的约束是寄存器宽度：8 个向量寄存器已被 6 个输出累加器（v0–v5）+ 1 个权重（v6）+ 1 个乘数（v7）占满（`EPV_VRF_WORDS=8`，`mv_n`/`vd_n` 均为 3 位编码）。任何"权重跨 tile 复用"的次序都要同时保活多于 6 个累加器，软件层无解。**真正可省的是权重读取次数，但其杠杆在向量寄存器数量，不在循环次序。**

## 交给第 8 天的 RTL 选项（上限，须实测）

VRF 加宽后改用更大 tile（每权重 LVB 仍服务 tile 内全部输出像素）：

| VRF | tile | tile 数 | 权重 LVB | 等待节省/遍 | 激活标量读 | 整网估算 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8（现状） | 3×2 | 6 | 864 | — | 1,920 | — |
| 11 | 3×3 | 4 | 576 | −1,440 | 1,600 | ≈−2,717/张（5.3%） |
| 14 | 4×3 | 3 | 432 | −2,160 | 1,472 | ≈−4,026/张（7.9%） |
| 20 | 3×6 | 2 | 288 | −2,880 | 1,280 | ≈−5,434/张（10.6%） |

- 整网按官方集平均 51,239.14 周期、平均 1.5437 遍第二层（5,437 次镜像复算）折算；12×12 夜景单遍 4×3 tile 约省 3,600 周期/遍（现 48,282.46）。
- 代价：VRF 每加 1 个寄存器 +128 bit 触发器；14 寄存器 ≈ +768 FF，读端口 14:1 的 128 位 mux 变宽。3 位寄存器字段必须扩成 4 位 → 改 `epv32_defs.vh`、`epv32_epv.v` 字段、`epv32_hw.h` 全部 intrinsic 编码、`regalloc` 与生成器，并重验 AutoTile 29/29、扩展指令编码核对、RISC-V 指令测试 66/66 和 FPGA 时序/LUT/BRAM。
- 上述节省按"激活加载保持 1 周期、寄存器不溢出"估的上限；tile 体变大后代码体积与标量寄存器压力都会增加，实际收益以第 8 天构建对照内核实测为准。若单层收益被整网摊薄，按任务书保留原内核。

## 复现

```powershell
# 全量（重建兼容 RTL、追踪 bench、两个固件仿真、形式分析）
python -B 02_验证与工具/tools/trace_conv2_weights.py
# 只重算形式分析（复用 sim/ 与 measurements.json）
python -B 02_验证与工具/tools/trace_conv2_weights.py --analyze-only
# AutoTile 生成器回归
python -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q   # 29 passed
```

- 两个对照固件包在 `firmware/fused_unpaired_bundle` 与 `firmware/current_bundle`（后者由 `-ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks` 构建）。仿真前需把 `firmware_lo.mem`/`firmware_hi.mem` 复制进运行目录，输入 `image10.mem` 放在运行目录上一级。
- 生成器（`02_验证与工具/tools/autotile/codegen.py`）权重打包模型与实测一致：`unique=576` 字、重复 `[6]`；逐 (oc组, tile, q, tap, lane) 展开见 `weight_access_model.csv`（3,456 行）。
- 汇总：`summary.json`、`summary.csv`、`measurements.json`；兼容 RTL 的唯一改动（Icarus 13 的 `mrun` 声明前置）归档在 `rtl_icarus_compat/COMPAT_NOTE.txt`。

## 口径与局限

- 周期数来自 Icarus 行为仿真（与正式 Verilator 流同源 RTL），实板 15,405 与仿真窗口差 33 周期属计数窗口差，未影响逐读统计。
- "每 LVB 5 周期等待"来自 `vector_busy=4,460 = 892×5` 的实测恒等式，不是逐事件测量；`weight_reads.csv` 的 cycle 列可用于逐事件复核。
- 本目录只读追踪，不修改生成器默认内核、RTL 源码与正式固件；第 8 天的内核改动应另起目录并保留本目录作为基线。
