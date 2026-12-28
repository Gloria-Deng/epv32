# 10×10 图像模型 conv1：可选 4×4 / 二十寄存器候选

**正式版已采用 4×4 首层。** 下列开发记录保留了选择过程。独立工程验收与正式运行命令（ACCEPTANCE.md）

## 结论

在隔离副本 `E:/codexproject/epv32_conv1_4x4_work` 中实现 opt-in `conv1_wide_tile=(4,4)`。conv1 的每个 4×4 输出 tile 使用：

- `v0..v15`：16 个像素累加器；
- `v18`：当前 tap / input-channel chunk 的权重；
- `v19`：乘数；
- 分配器 `spills=0`、`reloads=0`、`spill_slots=0`；生成 C 的 conv1 函数没有 `at_spill` 或 `epv_svb`。

四个 4×4 tile 覆盖 8×8 输出。旧 4×3 首层、6×3 二层和 12×12 4×4 路径保持原生成字节。

## 整固件 Icarus A/B

同一 `image10.mem`、同一正式二十寄存器 RTL、同一 bench，只替换固件中的 AutoTile C。基线为已采纳的 4×3 首层 + 6×3 二层固件。

| 指标 | 4×3 基线 | 4×4 候选 | 变化 |
|---|---:|---:|---:|
| conv1 周期 | 8,747 | 8,252 | **−495（−5.66%）** |
| conv2 周期 | 10,594 | 10,594 | 0 |
| pool+FC 周期 | 2,600 | 2,600 | 0 |
| 整图周期 | 22,354 | 21,859 | **−495（−2.21%）** |
| 权重 LVB 发射次数 | 216 | 144 | **−72（−33.33%）** |
| 权重读取字数 | 864 | 576 | −288 |
| bias LVB 发射次数 | 24 | 16 | −8 |
| multiplier LVB 发射次数 | 4 | 4 | 0 |
| conv1 活跃区标量读次数 | 1,132 | 1,108 | −24 |
| 固件 `.bin` 字节 | 33,468 | 33,152 | **−316** |

首轮分数 `233171436, 3722707948, 58384`、镜像决定 `769`、镜像周期 `0`、最终五分数 `4293525484, 917477, 262124, 4292739044, 4293132304` 与基线逐项完全相同。

原始证据：ab_metrics.json（ab_4x4/ab_metrics.json）、counts.txt（ab_4x4/counts.txt）、candidate.json（candidate.json）。

## 正确性与默认路径

- AutoTile 回归：**38 passed**。
- 独立朴素 Python：63 个输入（24 个模型样本 + 32 随机 + 5 常量 + 2 极端交替）共 **64,512 字节，mismatch=0**。见 byte_check.json（byte_check/byte_check.json）。
- 默认 4×3 首层 + 6×3 二层生成 C 与基线逐字节相同；候选只改变 conv1 函数，conv2 及以后完全一致。
- 12×12 four-rows、3×4、4×4 与 10×10 4×3 历史路径 SHA-256 全部锁定。
- 机器码核验：conv1 中 16 个 VMAC4S 静态指令的目的寄存器集合恰为 `v0..v15`，权重寄存器均为 `v18`；乘数均为 `v19`。

## 复现

```powershell
python -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
python 03_实验与结果/results/bench/image_conv1_4x4_20261206/conv1_4x4_candidate.py --baseline-src 03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate --out 03_实验与结果/results/bench/image_conv1_4x4_20261206/candidate
python 03_实验与结果/results/bench/image_conv1_4x4_20261206/check_conv1_4x4_bytes.py --candidate-src 03_实验与结果/results/bench/image_conv1_4x4_20261206/candidate --out 03_实验与结果/results/bench/image_conv1_4x4_20261206/byte_check
python 03_实验与结果/results/bench/image_conv1_4x4_20261206/run_conv1_4x4_ab.py --previous-src 03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate --new-src 03_实验与结果/results/bench/image_conv1_4x4_20261206/candidate --out 03_实验与结果/results/bench/image_conv1_4x4_20261206/ab_4x4
```

## PYNQ-Z2 10×10 实板验收

正式常驻入口在 30.303 MHz 下重跑 21,469 张五来源图片，每次核对 38 项，逐图零差异，正确数仍为 11,788。

| 项目 | 4×3 首层 | 4×4 首层 | 变化 |
|---|---:|---:|---:|
| conv1 每遍周期 | 8,748 | **8,253** | **−495（−5.66%）** |
| conv2 每遍周期 | 10,577 | 10,577 | 0 |
| pool+FC 周期 | 2,609 | 2,609 | 0 |
| 整图平均周期 | 36,025.85 | **35,245.23** | **−780.62（−2.17%）** |
| 整图 P95 周期 | 46,042 | **45,052** | **−990（−2.15%）** |
| 单遍平均周期 | 22,368.10 | **21,873.10** | −2.21% |
| 两遍平均周期 | 46,037.64 | **45,047.64** | −2.15% |
| 图像固件 | 33,468 B | 33,152 B | −316 B |
| 常驻固件 | 23,352 B | 23,036 B | −316 B |

所有图片的 conv1 与整图周期均下降，conv2 和 pool+FC 逐行不变。逐图结果（board_batch_4x4.csv） · 38 项对照（board_batch_4x4_compare.json） · 周期汇总（board_cycle_summary.json）

**采纳决定**：同分数、所有图片周期下降、固件变小、位流无需改动，采纳 4×4 首层。12×12 与语音使用原固件和位流，不受影响。

## 修改边界

只修改 `02_验证与工具/tools/autotile/codegen.py`、`02_验证与工具/tools/autotile/tests/test_autotile.py`，并新增本结果目录。没有修改 RTL、flow、sw 或 tb。Icarus 的 RTL 副本由脚本生成，唯一逻辑外编辑是声明顺序移动。
