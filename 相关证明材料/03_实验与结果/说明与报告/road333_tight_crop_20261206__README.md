# 333 个道路目标：原图准确裁剪后的十分类

## 结论

严格按人工目标框从原图取框内像素，直接用 Lanczos 缩放到 32×32，再用正式 12×12 `vehicle_selected` 权重和整数路径分类，结果为 **15/333，4.50%**。15 个全部来自 MIO-TCD，TrafficNight 夜间为 0/225。也就是说，即使已经人工确认并准确裁出同一辆车，现有分类器和取景方式仍只能认对 15 个。

为避免把“紧裁”与“训练取景”混为一谈，本实验同时保存第二个直接像素口径：沿用训练的 1.24 倍矩形取景、按目标宽高比保留内部画面和 3 px 上下文，但裁剪坐标直接锚定原图像素，不经过 `aerial_region` 的宽高归一化。该结果为 **27/333，8.11%**。作为明确对照，原有 `aerial_region` 训练标记取景为 **28/333，8.41%**。

因此，定位不是唯一瓶颈。即使去掉定位误差，十分类仍然大面积错误；不同裁剪口径也会明显改变结果，不能把 15/333 或 28/333 单独解释成分类器的绝对上限。

## 三种口径

| 口径 | 正确数 | MIO-TCD | TrafficNight 夜间 | 汽车 | 卡车 | 汽车/卡车互判 | 落入其余八类 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exact_bbox` | 15/333 | 15/108 | 0/225 | 9/187 | 6/146 | 29 | 289 |
| `pixel_training_1p24` | 27/333 | 24/108 | 3/225 | 19/187 | 8/146 | 17 | 289 |
| `aerial_region` | 28/333 | 18/108 | 10/225 | 13/187 | 15/146 | 18 | 287 |

- `exact_bbox`：人工像素框 `(left, top, width, height)` 直接作为 PIL `resize(box=...)` 的浮动坐标，输出 32×32。只含框内像素，不加上下文；非正方形框会拉伸到 32×32。
- `pixel_training_1p24`：直接使用原图像素计算 1.24 倍矩形取景，内部画面短边按训练的 `patch_short = clip(2 * round(14 * ratio), 12, 28)` 生成，再按训练方式与普通 32×32 图做 3 px 混合。它不使用 `aerial_region` 的宽高归一化。
- `aerial_region`：仅作明确对照，复用现有训练标记入口。其 RGB、INT8 和 3,330 个分数与 `road333_attribution/day5_rgb_views.npz`、`manual_views.npz` 逐项相同。

MIO-TCD 文件名没有拍摄时间，昼夜分组记为 `unknown`；TrafficNight 记为 `night`。来源、车型、昼夜和来源×车型的完整计数见 group_counts.csv（group_counts.csv）。

## 与既有结果的关系

| 项目 | 正确数 |
|---|---:|
| 存档固定输入 | 13/333 |
| 训练标记取景 | 28/333 |
| 自动入口按类别名称 | 15/333 |
| 自动入口选中本车且分对 | 9/333 |
| 自动入口分对但未选中本车 | 6/333 |

自动入口的 15 个不能当作定位成功率。当前几何口径使用 geometry_corrected/targets.csv（../road333_attribution/geometry_corrected/targets.csv） 的 `selected` 字段，得到 9 个选中且分对、6 个未选中但碰巧分对。`day5_views.csv` 的选择标志早于这次几何修正，不能用于当前 9/6 拆分。

`exact_bbox` 与 `aerial_region` 的逐目标关系为：两者都对 5 个、仅紧裁对 10 个、仅 `aerial_region` 对 23 个、两者都错 295 个。三种口径没有任何一个目标的 RGB、INT8 或分数完全相同，说明这次差异来自实际输入像素，不是后处理或舍入。

## 整数路径与核验

模型固定为 vehicle_selected（../image_cifar102_adaptation_20261205/vehicle_selected/）：

- `cifar_int8.h` SHA-256：`442c23ab4becdb48a8fe67fa1dd6f38236621e5b6a9566e91544c2428916ef7c`
- `cifar_quadrants.npz` SHA-256：`34a1d15126f28038933597bda0d6f56a2700427c6bb1f87e8270552f34d1c38a`

推理顺序为 `load_model → forward_int8 → load_head → scores_from_features`。每个 32×32 RGB 输入同时走 `quantized_pixels(area_pixels(..., 12))`，与网络 `a0` 前 3 通道逐字节比较，333 个目标全部一致。

verify_outputs.py（verify_outputs.py） 回读检查了 999 行预测、所有分数、预测、INT8/RGB 哈希、分组加总，以及 333 个紧裁从原图重新生成的结果。`exact_bbox` 原图重建差异为 0，保存的 INT8 与网络 `a0` 全等，保存的分数与整数网络全等。结果见 verification.json（verification.json） 和 logs/verify.txt（logs/verify.txt）。

## 文件

| 文件 | 内容 |
|---|---|
| run_tight_crop.py（run_tight_crop.py） | 从原图生成三种视图、整数推理、分组和人工复核图 |
| verify_outputs.py（verify_outputs.py） | 回读 NPZ/CSV，重建原图裁剪并复算整数网络 |
| summary.json（summary.json） | 主要数字、模型哈希、方法、限制 |
| verification.json（verification.json） | 回读核验结果 |
| predictions.csv（predictions.csv） | 999 行，每目标每口径一行，含十类分数、预测、正确标志和哈希 |
| group_counts.csv（group_counts.csv） | 来源、车型、昼夜、来源×车型分组 |
| confusion_matrices.csv（confusion_matrices.csv） | 三种口径的十分类混淆计数 |
| crop_geometry.csv（crop_geometry.csv） | 人工像素框、原图尺寸、直接像素训练取景的实际裁剪坐标 |
| exact_bbox_views.npz（exact_bbox_views.npz） | 333 个准确紧裁的 `pixels`、`rgb`、`scores`、`expected_scores`、`predictions`、`labels`、`ids` |
| pixel_training_1p24_views.npz（pixel_training_1p24_views.npz） | 333 个直接像素训练取景，字段同上 |
| aerial_region_views.npz（aerial_region_views.npz） | 333 个既有训练标记对照，字段同上 |
| review_selection.csv（review_selection.csv） | 20 个代表目标及选取原因 |
| review/review_correct.jpg（review/review_correct.jpg） | 紧裁正确样例 |
| review/review_errors.jpg（review/review_errors.jpg） | 紧裁错误样例，含汽车判卡车、卡车判汽车、落入其余八类和夜间目标 |
| review/review_transitions.jpg（review/review_transitions.jpg） | 紧裁与 `aerial_region` 结果不同的样例 |
| logs/run.txt（logs/run.txt） | 完整运行输出 |
| logs/verify.txt（logs/verify.txt） | 回读核验输出 |
| board_exact_333.csv（board_exact_333.csv） | 333 个紧裁在正式 5×3 固件上的逐行分数与周期 |
| board_exact_333.json（board_exact_333.json） | 实板复核摘要 |

`exact_bbox_views.npz` 面向现有 run_exact_int8.ps1（../next10_delivery_20261216/run_exact_int8.ps1） 保留了 `expected_scores` 和 `ids` 字段；`expected_scores` 与 `scores` 逐项相同。

## 复现命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -u -B 03_实验与结果/results/bench/road333_tight_crop_20261206/run_tight_crop.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_tight_crop_20261206/logs/run.txt
python -u -B 03_实验与结果/results/bench/road333_tight_crop_20261206/verify_outputs.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_tight_crop_20261206/logs/verify.txt
```

## 实板复核

root 使用正式 20 VRF、12×12 首层 5×3 固件，在同一 PYNQ-Z2、30.303 MHz 上直接提交 `exact_bbox_views.npz` 的 333 个 INT8，不再次缩放或量化。3,330 个类别分数和 333 个预测全部与电脑一致，分数差异 0、预测差异 0。首层均为 13,124 周期，整图平均 36,604.07 周期，P95 36,608。逐行结果和摘要见 board_exact_333.csv（board_exact_333.csv） 与 board_exact_333.json（board_exact_333.json）。

```powershell
& ./03_实验与结果/results/bench/next10_delivery_20261216/run_exact_int8.ps1 -InputNpz 03_实验与结果/results/bench/road333_tight_crop_20261206/exact_bbox_views.npz -Output 03_实验与结果/results/bench/road333_tight_crop_20261206/board_exact_333.csv -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_conv1_5x3_30mhz -CredentialPath (Resolve-Path '../04_本机运行/本机配置/board-ssh.xml').Path
```

本实验的电脑整数路径和实板复核均已通过，没有修改正式源码或既有结果。

## 限制

1. 15/333 只对应“框内像素直接缩放到 32×32”这一具体取景，不是所有可能裁剪方式的理论上限。保留训练上下文时，直接像素口径为 27/333。
2. 本实验使用人工框，不估计自动定位漏检、误检或无车照片误报。
3. TrafficNight 的 225 个目标在紧裁下为 0/225。夜间小目标、低照度和训练取景差异都可能影响结果，当前数据不能把这些因素完全分开。
4. MIO-TCD 的昼夜未知，不能把 108 个目标全部当作白天样本。
5. 实板复核覆盖的是保存的 333 个紧裁 INT8；原图裁剪、CPU 整数分数和实板分数已逐项一致。
