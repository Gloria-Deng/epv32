# 第 6 天：12×12 INT8 十类候选训练

本日固定第 5 天的正确 JSON 框和 `pixel_training_1p24` 取景，在相同数据、起点和训练预算下比较普通微调与旧模型教师约束。两个候选都成功生成现有芯片可运行的固件，并在 PYNQ-Z2 上各核对 48 个输入，分数和预测差异均为 0。

## 结论：两个候选都不采用

普通微调把夜间从 10/225 提到 73/225、MIO 从 24/108 提到 58/108，但八个保留来源全部退步。教师约束版本夜间为 20/225、MIO 为 47/108，保留来源退步较小，但 CIFAR-10、CIFAR-10.1、CIFAR-10.2、STL-10 和 CINIC-10 仍退步。两者都不满足“不得以旧来源退步换收益”的采用条件，正式十分类权重保持不变。

## 训练数据

| 集合 | 样本 | 汽车 | 卡车 |
|---|---:|---:|---:|
| MIO 训练 | 2,865 | 1,855 | 1,010 |
| TrafficNight 训练 | 1,767 | 1,101 | 666 |
| MIO 开发 | 374 | 232 | 142 |
| TrafficNight 开发 | 931 | 497 | 434 |

样本来自第 4 天按日期和照片隔离的整图数据，每个汽车或卡车对象单独生成一个 `pixel_training_1p24` 32×32 视图。MIO 训练侧已排除 13 张内容重复图片。没有已确认无车样本。

## 固定训练条件

- 起点：正式 `vehicle_selected` 12×12 模型。
- 3 轮，每轮 40 步，batch 由各来源固定抽样组成。
- 只训练第二层卷积和分类头，共 3,642 个参数；首层卷积和 BatchNorm 冻结。
- 汽车分类行保持起点不变。
- 普通微调只使用交叉熵。
- 教师约束只增加一项：在 CIFAR、CIFAR-10.2、STL-10、COCO、BDD、VisDrone、UAVDT、DroneVehicle 等保留来源上，用旧模型整数输出做 KL 蒸馏；夜间和 MIO 不增加蒸馏。
- 其余数据、抽样比例、优化器、学习率、轮数和随机种子完全一致。

| 方法 | 第 1 轮损失 | 第 2 轮损失 | 第 3 轮损失 | 最终蒸馏损失 |
|---|---:|---:|---:|---:|
| 普通微调 | 16.991 | 14.841 | 14.452 | 0 |
| 教师约束 | 67.163 | 64.336 | 62.842 | 3.445 |

## 夜间与 MIO 整数结果

| 集合 | 正式权重 | 普通微调 | 教师约束 |
|---|---:|---:|---:|
| TrafficNight 留出 225 | 10 | 73 | 20 |
| 其中汽车 133 | 3 | 38 | 11 |
| 其中卡车 92 | 7 | 35 | 9 |
| MIO 留出 108 | 24 | 58 | 47 |
| 其中汽车 54 | 18 | 46 | 33 |
| 其中卡车 54 | 6 | 12 | 14 |
| 333 合计 | 34 | 131 | 67 |
| TrafficNight 开发 931 | 27 | 339 | 98 |
| MIO 开发 374 | 103 | 217 | 175 |

普通微调在夜间留出上没有把原来正确的目标改错，63 个由错变对；MIO 有 35 个由错变对、1 个由对变错。教师约束在夜间留出有 11 个由错变对、1 个由对变错。

## 八个保留来源

| 来源 | 正式权重 | 普通微调 | 教师约束 |
|---|---:|---:|---:|
| CIFAR-10 | 5,975 | 4,639 | 5,623 |
| CIFAR-10.1 | 948 | 683 | 884 |
| CIFAR-10.2 | 985 | 730 | 913 |
| STL-10 | 3,846 | 2,819 | 3,616 |
| COCO | 104 | 96 | 104 |
| Open Images test | 218 | 202 | 220 |
| Open Images validation | 197 | 183 | 199 |
| CINIC-10 ImageNet | 590 | 463 | 553 |

普通微调在八个来源上都退步。教师约束在 COCO 持平，在两个 Open Images 上各多 2 张，但 CIFAR-10、CIFAR-10.1、CIFAR-10.2、STL-10 和 CINIC-10 仍退步，因此仍不采用。

## 板端核对

两个候选都用当前 20 VRF、首层 5×3、第二层 4×4 bias 复用配置生成固件。图像固件 37,100 B，常驻固件 23,940 B，可用栈 17,580 B，与正式版相同。

| 候选 | 输入 | 分数差异 | 预测差异 | 平均整图周期 | P95 |
|---|---:|---:|---:|---:|---:|
| 普通微调 | 48 | 0 | 0 | 36,510.50 | 36,516 |
| 教师约束 | 48 | 0 | 0 | 36,510.63 | 36,516 |

板端时钟 30.303 MHz。48 个输入包含 32 个夜间目标和 16 个 MIO 目标，直接发送保存的 12×12 INT8，不再次缩放或量化。逐行结果见 board_ordinary.csv（board_ordinary.csv） 和 board_teacher.csv（board_teacher.csv）。

## 采用决定与下一步

- 不采用普通微调：夜间收益很大，但保留来源退步过多。
- 不采用教师约束：保留效果较好，但夜间收益有限且仍有旧来源退步。
- 正式道路十分类继续使用 `vehicle_selected`。
- 第 7 天可把普通微调作为“新分类”实验组合之一，与旧定位和新定位交叉运行，但不得进入正式入口，除非在开发照片上同时满足夜间最终分对增加、MIO 和受保护来源不降、误触发不增。
- 第 9 天若最终仍不采用，只记录失败结论，不改正式权重或固件。

## 文件

| 文件 | 内容 |
|---|---|
| prepare_classification_data.py（prepare_classification_data.py） | 从正确框整图数据生成训练一致取景样本 |
| train_candidates.py（train_candidates.py） | 普通微调与教师约束固定预算训练 |
| evaluate_integer.py（evaluate_integer.py） | 夜间、MIO 和八来源整数比较 |
| integer_summary.csv（integer_summary.csv） | 各集合总体、汽车、卡车、猫狗和退步统计 |
| integer_by_class.csv（integer_by_class.csv） | 逐类正确数 |
| integer_results.npz（integer_results.npz） | 所有逐图十分数和预测 |
| training_summary.json（training_summary.json） | 固定训练条件与最终损失 |
| integer_verification.json（integer_verification.json） | 15 项整数核验，全部通过 |
| board_ordinary.json（board_ordinary.json） | 普通微调板端摘要 |
| board_teacher.json（board_teacher.json） | 教师约束板端摘要 |

## 复算命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/night_road_next10/day6_int8_candidate/prepare_classification_data.py
python -B 03_实验与结果/results/bench/night_road_next10/day6_int8_candidate/train_candidates.py --epochs 3 --steps-per-epoch 40 --threads 6
python -B 03_实验与结果/results/bench/night_road_next10/day6_int8_candidate/evaluate_integer.py
python -B 03_实验与结果/results/bench/night_road_next10/day6_int8_candidate/verify_integer.py
python -B 03_实验与结果/results/bench/night_road_next10/day6_int8_candidate/prepare_board_inputs.py
```

板端构建与运行使用现有 `02_验证与工具/tools/build_shared_inference.ps1` 和 `03_实验与结果/results/bench/next10_delivery_20261216/run_exact_int8.ps1`。本日没有修改正式分类权重、固件或道路入口。
