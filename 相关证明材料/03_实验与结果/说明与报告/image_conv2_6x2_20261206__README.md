# 12×12 第二层 6×2 / 4×3 / bias-reuse 验证与采纳（2026-12-06）

## 结论

**不改变 6×2 与 four-cols 的默认路径；bias-reuse 已实板采纳。** 当前 12×12 正式模型的 conv2 输出实际是 **8×8×16**，不是 6×6；现有 `four-rows=(3,4)` 在 8×8 上切成 **6 个 tile**，权重 LVB 为 864。可选 `6x2=(6,2)` 在 8×8 上切成 **8 个 tile**，权重 LVB 上升到 1,152，同图 Icarus conv2 周期 **21,723 → 24,305（+2,582）**，否决。`four-cols=(4,3)` 仍为 6 tiles，同图 conv2 **−13 周期（−0.06%）**，固件 **+740 B**，收益处于噪声量级，不作性能宣称。

补充评估结果：

- `four-cols=(4,3)` 仍为 6 tiles，权重计数不变；同图 conv2 **−13 周期（−0.06%）**，固件 **+740 B**。收益处于噪声量级，不作性能宣称。
- `four-rows + bias reuse` 保持 3×4 与 6 tiles，把 bias 钉在 v12、每个 oc 组只载一次；同图 Icarus conv2 **−140 周期（−0.64%）**、整图 **−140 周期（−0.33%）**、固件 **−4 B**。随后完成实板批量，结果见下节。

三个候选的十类首遍 int8 分数、十类最终 int16 分数、镜像/边界决定均与基线逐项相同。

## 实际形状与边界

仓库和基线头文件均为：

`12×12×16 → compact RGB 12×12×3 → conv1 10×10×16 → conv2 8×8×16`

每个 conv2 tile 的权重 LVB 数为 `4 个 oc 组 × 9 tap × 4 个输入 chunk = 144`。

| 内核 | y 分段 | x 分段 | tiles | 权重 LVB | 权重读取字 |
| --- | --- | --- | ---: | ---: | ---: |
| four-rows 3×4 | `0,4),[4,8)` | `[0,3),[3,6),[6,8)` | 6 | 864 | 3,456 |
| 6×2 | `[0,2),[2,4),[4,6),[6,8)` | `[0,6),[6,8)` | 8 | 1,152 | 4,608 |
| four-cols 4×3 | 主段 `[0,6)` 步长 3；尾段 `[6,8)` | 主段 `[0,4),[4,8)`；尾段 strip_width=6，即 `[0,6),[6,8)` | 6 | 864 | 3,456 |
| four-rows + bias reuse | 同 four-rows | 同 four-rows | 6 | 864 | 3,456 |

6×6 输出对应 **10×10 输入模型**。在该模型上，four-rows 已有 **3 tiles / 432 LVB**（主段 2 tiles + 尾段 1 tile），6×2 也是 **3 tiles / 432 LVB**，并不能减少 tile 数。`648 / 144 = 4.5` 也不是合法整数 tile 数。

## 同一 12×12 实图的 Icarus A/B

输入：`03_实验与结果/results/bench/image_resolution_20261205/image12.mem`。RTL：现有加宽 RTL 的 Icarus 兼容副本，唯一兼容改动仍是前置 `mrun` 声明；测试台为现有 `ab_bench12.v` 加只读计数器。基线在三轮 A/B 中均重复得到相同结果。

| 项目 | 基线 four-rows | 6×2 | four-cols 4×3 | four-rows + bias reuse |
| --- | ---: | ---: | ---: | ---: |
| conv1 周期 | 16,304 | 16,304 | 16,304 | 16,304 |
| conv2 周期 | 21,723 | 24,305 | 21,710 | 21,583 |
| pool+FC 周期 | 3,847 | 3,847 | 3,847 | 3,847 |
| 首遍整图周期 | 42,285 | 44,867 | 42,272 | 42,145 |
| 固件字节 | 36,892 | 35,788 | 37,632 | 36,888 |
| 固件变化 | — | −1,104 | +740 | −4 |
| 权重 LVB | 864 | 1,152 | 864 | 864 |
| 权重读取字 | 3,456 | 4,608 | 3,456 | 3,456 |
| bias LVB | 24 | 32 | 24 | 4 |
| 乘器 LVB | 4 | 4 | 4 | 4 |
| 全部 LVB | 892 | 1,188 | 892 | 872 |
| 全部 EPV 读取字 | 3,568 | 4,752 | 3,568 | 3,488 |
| conv2 内标量读 | 2,768 | 3,112 | 2,768 | 2,756 |

原始结果：[6×2（ab_6x2/counts.txt） · four-cols（ab_four_cols/counts.txt） · bias reuse（ab_bias_reuse/counts.txt）。机器可读汇总见 summary.json（summary.json）。

### 固件身份

| 固件 | SHA-256 |
| --- | --- |
| 基线 | `cc18bb6777320b9e669f6eb8499c66a8a26d63971e36212c3485d689c6c82a3b` |
| 6×2 | `a7b02eb837b7b7f0bd297303006d1473c973fe3ca2bd808f70edc610d2f1c690` |
| four-cols | `c72094e25c0c42cb5e00bd7caa0e94fe546b14849fb230a944e4256f45cdcad4` |
| bias reuse | `3698e865c37c3a8495862414bf4b043f170355e6e01dc03ea9b2d92cde54e265` |

## PYNQ-Z2 实板验收与采纳

正式常驻入口在 30.303 MHz 下重跑 23,645 张八来源图片，每次核对 38 项，逐图零差异，正确数仍为 12,863。

| 项目 | bias 复用前 | bias 复用后 | 变化 |
| --- | ---: | ---: | ---: |
| conv2 每遍周期 | 21,717 | **21,585** | **−132（−0.61%）** |
| conv1 每遍周期 | 16,305 | 16,305 | 0 |
| pool+FC 周期 | 3,820 | 3,820 | 0 |
| 整图平均周期 | 42,274.58 | **42,142.58** | **−132（−0.312%）** |
| 整图 P95 周期 | 42,279 | **42,147** | **−132（−0.312%）** |
| 图像固件 | 36,892 B | 36,888 B | −4 B |
| 常驻固件 | 23,720 B | 23,724 B | +4 B |

所有图片的 conv2 与整图周期都下降，conv1 和 pool+FC 逐行不变。另测 333 个车辆裁剪，正确数仍为 13，38 项零差异，平均周期 42,274.32→42,142.32。较原版 48,282.58 周期，12×12 累计下降 **12.72%**。逐图结果（board_batch_bias_reuse.csv） · 38 项对照（board_batch_bias_reuse_compare.json） · 周期汇总（board_cycle_summary.json） · 车辆裁剪（board_vehicle333_bias_reuse_compare.json）

**采纳决定**：同分数、同镜像决定、所有图片周期均下降，固件基本不变，满足性能采纳条件。正式构建 `--reuse-wide-conv2-bias auto` 已对 compact 12×12 启用，10×10 不受影响；`-ReuseWideConv2Bias off` 可复现旧路径。

## 正确性证据

1. **默认路径逐字节不变**：当前生成器以正式参数 `wide_conv2_tile="four-rows"` 重出的 12×12 C，与采纳基线 `autotile_cifar10_int8.c` 逐字节相同；生成文本 SHA-256 为 `73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e`。构建脚本每次编译候选前都强制检查这一点。API 默认值仍为 `wide_conv2_tile="row"`，未改 flow 或正式构建脚本。
2. **AutoTile 全量回归**：`34 passed in 8.32s`，见 autotile_regression.txt（autotile_regression.txt）。新增测试覆盖 6×6 上的 6×2、8×8 上的 four-cols、bias v12 钉寄存器、零 spill/reload，以及 12×12 默认 C 的固定 SHA-256。
3. **独立朴素 Python 逐字节校验**：三个候选各用 63 个探针（24 个模型样本、32 个固定种子随机样本、5 个常量样本、2 个交替极值），每个 conv2 输出 1,024 字节，共各 **64,512 字节、0 mismatch**。模型样本的 conv1 输入也由独立朴素 Python 计算；conv2 期望由直接 `(oy,ox,oc,ky,kx,ic)` 逻辑卷积计算，不调用 AutoTile reference 或生成调度。候选 C 在原生 GCC 的逐字节 EPV 指令模型上执行。见 6×2（byte_check_6x2/byte_check.json）、four-cols（byte_check_four_cols/byte_check.json）、bias reuse（byte_check_bias_reuse/byte_check.json）。
4. **整固件 A/B**：同一输入、同一 RTL、同一权重，所有非周期结果字相同，`Scores and mirror decision equal: True`。6×2 虽正确但更慢；four-cols 仅 −13 周期且增大固件；bias reuse 的 −140 周期只代表该单图 Icarus 窗口。

## bias-reuse 实现边界

- 12 个累加器使用 v0–v11；bias 钉 v12；权重钉 v14；乘数钉 v15；v13 空闲。共 15/16 个向量寄存器，零 spill/reload。
- bias 在每个 oc 组的 tile 循环外只载一次，各 tile 用 `VMAX8` 从 v12 复制到首累加器，再复制到其余 11 个累加器。
- 动态 bias LVB 从 `6 tiles × 4 oc 组 = 24` 降到 `4`；权重、乘数、tile 边界和量化操作均不变。
- 该参数在正式构建中对 compact 12×12 自动启用；API 默认 `reuse_wide_conv2_bias=False` 保持不变，10×10 仍走原路径。

## 改动范围与复现

仅修改 `02_验证与工具/tools/autotile/codegen.py`、`02_验证与工具/tools/autotile/tests/test_autotile.py`，并新增本目录。主流程随后在 `02_验证与工具/flow/pynq_z2/build.py` 与 `02_验证与工具/tools/build_shared_inference.ps1` 增加 `auto/off/on` 开关，并在 `02_验证与工具/tools/run_shared_inference.py` 登记新位流目录；RTL 与位流未改。

```powershell
python -B -m pytest 02_验证与工具/tools/autotile/tests/test_autotile.py -q
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly `
  -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected `
  -OutputDirectory E:/codexproject/conv2_bias_adopted_rebuild
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_bias_reuse_30mhz `
  -ImageTestPath E:/codexproject/epv32_cifar102_adaptation/all_sources.npz `
  -ImageResults E:/codexproject/conv2_bias_adopted_board.csv
$base = 'E:/codexproject/epv32_conv1_adopted_build12_v2_20261206/image10/src'
$here = '03_实验与结果/results/bench/image_conv2_6x2_20261206'
python -B "$here/conv2_6x2_candidate.py" --baseline-src $base --out "$here/candidate" --tile 6x2
python -B "$here/conv2_6x2_candidate.py" --baseline-src $base --out "$here/candidate_four_cols" --tile four-cols
python -B "$here/conv2_6x2_candidate.py" --baseline-src $base --out "$here/candidate_bias_reuse" --tile four-rows --reuse-bias
python -B "$here/check_conv2_6x2_bytes.py" --baseline-src $base --candidate-src "$here/candidate" --out "$here/byte_check_6x2" --tile 6x2
python -B "$here/check_conv2_6x2_bytes.py" --baseline-src $base --candidate-src "$here/candidate_four_cols" --out "$here/byte_check_four_cols" --tile four-cols
python -B "$here/check_conv2_6x2_bytes.py" --baseline-src $base --candidate-src "$here/candidate_bias_reuse" --out "$here/byte_check_bias_reuse" --tile four-rows --reuse-bias
python -B "$here/run_conv2_6x2_ab.py" --previous-src $base --new-src "$here/candidate" --out "$here/ab_6x2" --tile 6x2
python -B "$here/run_conv2_6x2_ab.py" --previous-src $base --new-src "$here/candidate_four_cols" --out "$here/ab_four_cols" --tile four-cols
python -B "$here/run_conv2_6x2_ab.py" --previous-src $base --new-src "$here/candidate_bias_reuse" --out "$here/ab_bias_reuse" --tile four-rows --reuse-bias
```
