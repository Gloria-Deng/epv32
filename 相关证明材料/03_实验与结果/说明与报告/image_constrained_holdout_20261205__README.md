# CIFAR-10.2 卡车与新图源猫狗约束训练

本轮目标是在独立留出图片上改善 CIFAR-10.2 卡车和猫狗，同时不允许用另一来源或另一类别的退步换取收益。结果是：**找到了能提高猫、狗、卡车的候选，但它会明显伤害汽车类，因此没有合入。** 默认档和现有可选档保持不变。

## 冻结的口径

- 两个主要起点：`image_resolution_20261205/formal12` 与 `image_cifar102_adaptation_20261205/vehicle_selected`；`mixed12` 作为独立谱系对照。
- 全网候选：四个开发来源总体正确数均不低于三个现有 12×12 基线的最好值，CIFAR-10.2 卡车严格提高，COCO 猫狗不退步。
- 只改分类行的候选：来源总数不低于现役 `vehicle_selected`，四个来源的猫狗不退步，COCO 卡车不退步，CIFAR-10.2 卡车严格提高。
- 独立留出只用于冻结后的评估；未通过开发门槛的候选只作为已冻结诊断对象确认退步，不反过来调参。完整方案（plan.md）

## 独立留出

| 留出 | car | cat | dog | truck | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO validation | 146 | 68 | 61 | 42 | 317 |
| COCO train | 256 | 256 | 256 | 256 | 1,024 |
| Open Images test | 128 | 128 | 128 | 128 | 512 |

COCO validation 沿用原裁剪规则后只有 317 张合格图，因此保留全部合格候选。三套留出与既往 COCO/Open Images 图像 ID、Flickr 源图 ID 均无交集，两两之间也无源图交集。清单与去重（holdout_manifest.md）

## 开发集结果

所有方法都没有通过硬门槛。各方法最佳候选（development_summary.csv） · 逐候选开发结果（selection_full/development.csv）

| 候选 | CIFAR-10 / 4,000 | CIFAR-10.2 / 2,000 | STL-10 / 900 | COCO / 450 | CIFAR-10.2 卡车 / 200 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 现役 `vehicle_selected` | 2,442 | 976 | 470 | 171 | 123 | 基线 |
| 全网约束训练最佳 | 2,450 | 933 | 477 | 176 | 108 | CIFAR-10.2 退步 |
| 四行拟合最佳 | 2,385 | 945 | 451 | 180 | 111 | 多来源退步 |
| 猫行起点偏置搜索 | 2,419 | 977 | 470 | 175 | 130 | CIFAR-10 少 23 张 |
| 冻结汽车行偏置搜索 | 2,429 | 977 | 476 | 174 | 123 | 卡车未严格提高 |
| 网格/插值搜索 | 2,442 | 976 | 470 | 171 | 123 | 没有更好候选 |

最接近的候选只修改分类头，卷积权重和输入处理不变。它在开发集把 CIFAR-10.2 卡车提高 7 张、COCO 猫狗各提高 2/5 张，但 CIFAR-10 总体少 23 张，因此不进入采用流程。候选选择（selection_bias_cat_base/selection.json）

## 冻结诊断候选的独立留出实板

为避免开发集过拟合，最接近的候选在开发集失败后即冻结，只在新留出上各评估一次，不再据此调参。PYNQ-Z2 为 30.303 MHz，候选与现役使用同一 FPGA 配置、同一 12×12 单遍入口。

| 留出 | 现役正确 | 候选正确 | 改对 / 改错 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| COCO validation | 81 / 317 | 86 / 317 | 10 / 5 | +5 |
| COCO train | 341 / 1,024 | 350 / 1,024 | 29 / 20 | +9 |
| Open Images | 230 / 512 | 240 / 512 | 18 / 8 | +10 |
| **合计** | **652 / 1,853** | **676 / 1,853** | **57 / 33** | **+24** |

总体提高 1.30 个百分点，但逐类结果说明这不是安全的通用提升：

| 类别 | 现役正确 | 候选正确 | 改对 / 改错 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 汽车 | 212 / 530 | 187 / 530 | 0 / 25 | **−25** |
| 猫 | 155 / 452 | 178 / 452 | 28 / 5 | +23 |
| 狗 | 100 / 445 | 118 / 445 | 18 / 0 | +18 |
| 卡车 | 185 / 426 | 193 / 426 | 11 / 3 | +8 |

汽车类没有一张被改对，只有 25 张由正确变错；猫、狗、卡车的收益则稳定出现在三套留出。这正是“以另一类退步换目标类提升”的反例，不能采用。逐类实板（board_holdout_by_class.csv） · 逐来源实板（board_holdout_by_source.csv）

## 历史回归集实板

同一候选在 23,645 张历史回归图上总体由 12,863 降到 12,831，少 32 张。CIFAR-10 少 38 张、CIFAR-10.2 少 5 张、Open Images validation 少 2 张、CINIC-10 少 3 张；STL-10 多 8 张、COCO 多 6 张、Open Images test 多 4 张。CIFAR-10.2 卡车仍为 121/200，没有保留开发集上 +7 的收益。逐来源（board_by_source.csv） · 逐类（board_by_class.csv）

候选和现役的平均板内周期均约 48,282.5，差异小于 0.11 周期；本次改的是分类头，不改变卷积计算量。

## 正确性核对

- 候选与现役在 23,645 张回归图上的 236,450 个最终分数分别与电脑整数参考逐项相同。
- 候选与现役在 1,853 张独立留出上的 18,530 个最终分数分别与电脑整数参考逐项相同。
- 候选只改变 `cifar_quadrants.npz`，`cifar_int8.h` 与现役逐字节相同。
- 两套固件使用相同构建选项，常驻程序均为 23,212 字节，剩余栈 18,308 字节。候选整数核对（candidate_integer_check.txt） · 现役整数核对（baseline_integer_check.txt） · 留出整数核对（holdout_integer_check.txt）

## 决策与后续

**不采用本轮任何新权重。** 现役 `vehicle_selected`、默认 10×10 均衡档和现有可选混源档均保持不变。后续若继续，应优先保护汽车行：只允许猫、狗、卡车行变化，或把汽车正确数作为硬约束；不要再用汽车退步换猫狗卡车收益。由于独立留出已用于冻结诊断对象的确认，下一轮应另留一套新图源，避免重复选择。

## 复跑

数据准备和训练脚本均在 `02_验证与工具/tools/`。原始留出 NPZ 位于 `E:/codexproject/epv32_constrained_holdout_20261205/`。

```powershell
python -B 02_验证与工具/tools/prepare_cifar_constrained_holdout.py --help
python -B 02_验证与工具/tools/train_cifar_constrained.py --help
python -B 02_验证与工具/tools/fit_cifar_focus_rows.py --help
python -B 02_验证与工具/tools/search_cifar_focus_bias.py --help
python -B 02_验证与工具/tools/eval_cifar_constrained.py --help
```

实板复跑使用 `-HighResolution -SinglePass`，分别指定候选与现役的 `-OverlayDirectory` 和 `-ImageModelDirectory`。候选构建命令见 构建日志（build_candidate.txt），现役构建见 构建日志（build_baseline.txt）。
