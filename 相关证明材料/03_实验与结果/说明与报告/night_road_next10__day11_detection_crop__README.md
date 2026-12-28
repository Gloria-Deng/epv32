# 第 11 天任务 5：真实检测框与训练误差扰动

## 结论

1. 训练集实测没有编造误差：948 张原图、4,632 个汽车/卡车目标中，只有 1,463 个存在 IoU ≥ 0.50 的真实检测候选，匹配率 31.58%。MIO 为 1,092/2,865（38.12%），TrafficNight 为 371/1,767（21.00%）。其余 3,169 个目标明确记为未匹配，不给它们生成虚假的偏移量。
2. 正确取景相对真实检测取景的损失只在一部分分类器上存在。在 128 个两边都有框的开发目标上，正式 `vehicle_selected` 从正确框 22 个降为真实检测框 16 个；day6 普通微调从 70 个变为 71 个；本次扰动候选从 73 个变为 71 个。不能把普通微调的车型收益归因于检测框取景损失。
3. 按训练集匹配误差做扰动训练没有补齐这一损失。候选在正确框上从 89 提到 92 个，但在真实检测框上仍为 71 个，与普通微调相同；正式自动单选框上也只从 43 提到 44 个。
4. 不采用本次扰动候选，也不修改正式分类权重、检测器、取景参数或固件。候选在八个保留来源上全部低于正式模型。当前更直接的瓶颈是检测覆盖和单选：182 个开发目标中只有 128 个有可用候选，正式单选只覆盖 78 个。

## 固定条件

- 检测器：修正后 epoch2（../../../../experiments/道路类别修正/epoch2/yolox_road_car2.onnx），SHA256 `bb821407a85282d42be05e162c12d4142571068f423f42d8501d305dce9136f8`。
- 正式分类：vehicle_selected（../../image_cifar102_adaptation_20261205/vehicle_selected/），`cifar_int8.h` SHA256 `442c23ab4becdb48a8fe67fa1dd6f38236621e5b6a9566e91544c2428916ef7c`。
- 普通微调：day6 ordinary（../day6_int8_candidate/ordinary/），`cifar_int8.h` SHA256 `0f13ae9e1f6e78cf05de83d9e87d39494b0eed1ce59dd13f2cf5280eb888475f`。
- 原图、12×12 面积量化、整数网络、分类头修正与 day6/day7 相同。正式人工框路径的十分数与 day7 归档逐项相同；正式自动路径的十分数与修正后 epoch2 归档逐项相同。
- 开发集为 152 张原图、182 个注册目标。检测候选直接复用固定 epoch2 的 candidates.csv（../../../../experiments/道路类别修正/epoch2/evaluation/candidates.csv） 和 targets.csv（../../../../experiments/道路类别修正/epoch2/evaluation/targets.csv）。

## 四种取景口径

| 口径 | 框来源 | 用途 |
|---|---|---|
| `manual_pixel_training` | 正确人工框，走 day5/day6 的 `pixel_training_1p24` | 正确取景参照，不是自动结果 |
| `detector_matched` | 从真实候选中取与该目标 IoU 最大的框，要求 IoU ≥ 0.50 | 离线关联后的取景比较，不是自动单选 |
| `detector_auto` | epoch2 正式优先级单选且 `selected=1` 的框 | 真实自动入口，覆盖 78 个目标 |
| `perturbed_train_error` | 人工框加一个从训练集匹配误差中抽取的联合残差 | 离线模拟，不进入验证图自动选择 |

`detector_matched` 和 `detector_auto` 的裁剪只读真实候选框和真实置信度，使用原有 `aerial_detail`。人工框只用于离线计算 IoU、归属和评分，不用于替换候选、改变排序或补框。低置信度候选按原逻辑回退到整图，不提高置信度。

## 训练集检测误差

每张训练图只做一次完整 416×416 前向，检测器看不到人工框。逐个汽车/卡车标注与全部置信度 ≥ 0.10 的真实车辆候选计算 IoU，取最大者。误差分布只使用 IoU ≥ 0.50 的 1,463 对；中心位移同时记录像素值和相对人工框宽高的比例，宽高误差记录检测框/人工框比值及自然对数。扰动直接抽取同一个目标的 `dx/GT宽, dy/GT高, log(w比), log(h比)` 四元组，保留中心与缩放的联合关系。

| 指标 | 中位数 | P05 | P95 | 最小值 | 最大值 |
|---|---:|---:|---:|---:|---:|
| 中心 dx，像素 | 0.16 | -18.59 | 28.26 | -70.85 | 64.50 |
| 中心 dy，像素 | 0.35 | -14.79 | 12.47 | -50.59 | 90.19 |
| dx / 人工框宽 | 0.0018 | -0.1246 | 0.1463 | -0.2897 | 0.3205 |
| dy / 人工框高 | 0.0063 | -0.1311 | 0.1523 | -0.2530 | 0.3755 |
| 检测宽 / 人工宽 | 0.981 | 0.686 | 1.175 | 0.527 | 1.611 |
| 检测高 / 人工高 | 1.010 | 0.734 | 1.246 | 0.542 | 1.642 |
| IoU | 0.811 | 0.539 | 0.959 | 0.502 | 0.993 |

全部 4,632 个目标的最佳候选 IoU 中位数为 0，P75 为 0.658。匹配子集的 IoU 分布不能代表未匹配目标。完整分位数和分来源结果见 train_error_summary.csv（train_error_summary.csv）、train_error_distribution.json（train_error_distribution.json），逐目标见 train_detection_targets.csv（train_detection_targets.csv）。

## 同一辆车的三种框比较

下表固定 128 个同时具有正确框、真实匹配检测框和训练误差扰动框的开发目标。其他八类、猫/蛙和汽车卡车互换均按这 128 个目标计算。

| 分类器 | 取景 | 十类正确 | 其余八类 | 猫或蛙 | 汽车→卡车 / 卡车→汽车 | 二选一正确 | 一律猜汽车 |
|---|---|---:|---:|---:|---:|---:|---:|
| 正式 | 正确框 | 22 | 97 | 40 | 1 / 8 | 22/31 | 83 |
| 正式 | 真实检测框 | 16 | 103 | 37 | 1 / 8 | 16/25 | 83 |
| 正式 | 训练误差扰动 | 16 | 105 | 38 | 1 / 6 | 16/23 | 83 |
| 普通微调 | 正确框 | 70 | 19 | 11 | 14 / 25 | 70/109 | 83 |
| 普通微调 | 真实检测框 | 71 | 19 | 11 | 13 / 25 | 71/109 | 83 |
| 普通微调 | 训练误差扰动 | 70 | 20 | 17 | 15 / 23 | 70/108 | 83 |
| 扰动候选 | 正确框 | 73 | 19 | 12 | 11 / 25 | 73/109 | 83 |
| 扰动候选 | 真实检测框 | 71 | 19 | 11 | 12 / 26 | 71/109 | 83 |
| 扰动候选 | 训练误差扰动 | 71 | 19 | 17 | 14 / 24 | 71/109 | 83 |

正确框变为真实检测框时：

- 正式模型净少 6 个：9 个由对变错，3 个由错变对。
- 普通微调净多 1 个：9 个由对变错，10 个由错变对。
- 扰动候选净少 2 个：10 个由对变错，8 个由错变对。

二选一的分母只统计最高分已经落到汽车或卡车的目标，与 day5 的 86/225 口径一致；其余八类不算二选一错误。一律猜汽车的正确数就是真实汽车数。

完整逐目标变化见 paired_changes.csv（paired_changes.csv），三种框的共同集合结果见 threeway_metrics.csv（threeway_metrics.csv）。

## 真实自动单选框

正式单选只覆盖 78/182 个目标，其中 MIO 58 个、TrafficNight 20 个。这里没有人工框补选。

| 分类器 | 十类正确 | MIO | TrafficNight | 其余八类 | 猫或蛙 | 汽车→卡车 / 卡车→汽车 | 二选一正确 | 一律猜汽车 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 正式 | 14/78 | 14/58 | 0/20 | 58 | 17 | 1 / 5 | 14/20 | 54 |
| 普通微调 | 43/78 | 38/58 | 5/20 | 10 | 5 | 8 / 17 | 43/68 | 54 |
| 扰动候选 | 44/78 | 39/58 | 5/20 | 9 | 5 | 7 / 18 | 44/69 | 54 |

正式模型仍是 14/78，与修正后 epoch2 归档一致。普通微调和扰动候选的自动框成绩较高，但两者都不能代替完整 182 个目标的十类成绩。

比例按同一行分母计算：正式模型正确框上其余八类 139/182（76.37%）、猫 44/182（24.18%）、蛙 13/182（7.14%）；普通微调正确框上其余八类 33/182（18.13%）、猫 15/182（8.24%）、蛙 5/182（2.75%）。正式自动框上其余八类 58/78（74.36%）、猫 13/78（16.67%）、蛙 4/78（5.13%）；普通微调自动框上其余八类 10/78（12.82%）、猫 5/78（6.41%）、蛙 0/78。每行精确比例见 metrics.csv（metrics.csv）。

全部 182 个目标的正确框结果：正式 29、普通微调 89、扰动候选 92。训练误差扰动框结果：正式 23、普通微调 91、扰动候选 91。扰动训练提高了正确框和模拟扰动框上的成绩，却没有提高真实检测框上的成绩。

## 八个保留来源

| 来源 | 正式 | 普通微调 | 扰动候选 |
|---|---:|---:|---:|
| CIFAR-10 | 5,975 | 4,639 | 4,566 |
| CIFAR-10.1 | 948 | 683 | 671 |
| CIFAR-10.2 | 985 | 730 | 727 |
| STL-10 | 3,846 | 2,819 | 2,795 |
| COCO | 104 | 96 | 97 |
| Open Images test | 218 | 202 | 201 |
| Open Images validation | 197 | 183 | 179 |
| CINIC-10 ImageNet | 590 | 463 | 455 |

扰动候选在八个来源上都低于正式模型，且多数低于普通微调。逐行结果见 retained_summary.csv（retained_summary.csv）。

## 训练候选

候选从正式 `vehicle_selected` 起点训练，保持 day6 普通微调的 3 轮、每轮 40 步、来源抽样比例、优化器、学习率、类别权重、汽车行冻结和量化流程。道路样本每次抽取时，以 0.5 概率使用训练集实测误差扰动框；MIO 原有 closeup 交替概率仍为 0.5。扰动随机数使用独立 generator，不改变 day6 的抽样随机序列。

本机原有 day6 NPZ 缓存已不存在。本次按 day6 的取景代码从原图重建道路训练输入；MIO closeup 按 `analyze_night_truck_loss.py` 记载的 1.35× 方形取景和 26 px 上下文公式重建。正式和普通微调分类权重仍直接使用归档文件，没有重训或替换。

day6 原脚本的 `batch[flipped] = batch.flip(-1)` 在当前 PyTorch 下会报形状错误。本次没有修改 day6 文件，只在独立副本中写成 `batch[flipped] = batch[flipped].flip(-1)`，保持每次只翻转被选中的样本。候选最终损失 14.6356，day6 普通微调归档最终损失 14.4521。候选文件保存在 perturbed/（perturbed/），不进入正式入口。

## 采用决定

- 不采用训练误差扰动候选：真实检测框没有改善，八个保留来源全部退步。
- 不调整裁剪参数：本次没有证据表明普通微调在真实检测框上的错误主要由裁剪参数造成。
- 保留正式模型和正式取景。正式模型确有正确框到检测框的可挽回损失，但普通微调在共同 128 个目标上没有同样损失。
- 下一步优先检查检测覆盖、候选阈值和单车选择，不把人工框成绩或汽车卡车二选一当作自动十类成绩。

## 限制

- 训练误差来自检测器训练图像，是训练集内的定位误差，不是独立测试误差。
- 31.58% 的匹配率说明匹配子集有明显选择偏差；未匹配目标没有可用框，无法从本实验知道它们被错误框代替时会怎样。
- `detector_matched` 是离线关联，不是可部署的自动选择；`perturbed_train_error` 是训练分布模拟，验证自动入口不使用它。
- MIO 的拍摄昼夜未知，TrafficNight 才能按夜间解释。
- 本次没有跑 PYNQ；整数分数使用已与归档核对的 CPU 路径。

## 复跑

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/run_all.ps1
```

也可以分阶段执行：

```powershell
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/measure_train_errors.py
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/summarize_train_errors.py
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/train_perturbed.py --stage inputs
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/train_perturbed.py --stage train
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/evaluate_crops.py
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/evaluate_retained.py
python -B 03_实验与结果/results/bench/night_road_next10/day11_detection_crop/verify_results.py
```

脚本需要本机已有的 YOLOX/PyTorch 依赖、第 1 天标注、固定 epoch2 模型、day6 普通微调权重和原始数据。临时 NPZ 写入 `E:/codexproject/day11_detection_crop/`。本任务只写当前结果目录，没有修改正式模型、固件或其他任务目录。

## 文件

| 文件 | 内容 |
|---|---|
| train_detection_targets.csv（train_detection_targets.csv） | 4,632 个训练目标的最佳真实候选、IoU、匹配状态和误差 |
| train_detection_candidates.csv（train_detection_candidates.csv） | 训练图实际检测候选 |
| train_error_summary.csv（train_error_summary.csv） | 全体、MIO、TrafficNight 的误差分位数 |
| train_crop_inputs.csv（train_crop_inputs.csv） | 4,632 个训练扰动框及其训练误差来源 |
| crop_inputs.csv（crop_inputs.csv） | 182 个开发目标的四种框、真实候选和自动选择状态 |
| predictions.csv（predictions.csv） | 每个模型、每种取景的逐目标十类分数和预测 |
| metrics.csv（metrics.csv） | 各取景总体、汽车/卡车、猫/蛙、互换错和参照结果 |
| threeway_metrics.csv（threeway_metrics.csv） | 128 个共同目标的三种框比较 |
| paired_changes.csv（paired_changes.csv） | 取景之间由对变错、由错变对的目标 ID |
| confusion_counts.csv（confusion_counts.csv） | 十类混淆计数 |
| integer_scores.npz（integer_scores.npz） | 逐目标整数分数 |
| crop_rgb.npz（crop_rgb.npz） | 四种取景的 32×32 RGB 输入 |
| decision.json（decision.json） | 采用决定、理由和关键数字 |
| verification.json（verification.json） | 19 项回读核验，全部通过 |
