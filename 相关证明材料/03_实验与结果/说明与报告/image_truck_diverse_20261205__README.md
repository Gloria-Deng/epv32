# 多拍摄方式卡车数据与来源保留训练

本轮同时加入 MIO-TCD 固定相机、TrafficNight 夜间数据，并调整了训练方法。三版候选都在同一批 333 张车图上提高，在 23,645 张历史图上退步，均未采用。单独增加新数据带来的收益尚待对照实验。

## 12 月 5 日复核与修正

原工程包中，严格版训练程序把应逐类检查的编号写成了 1、2、3，对应汽车、鸟、猫。狗的编号是 5。撤销一次训练更新时，原程序也保留了 AdamW 的步数及两个累积量。已按正式类别表选择汽车、猫、狗，在放弃更新时一并恢复参数和 AdamW 状态，并让跨轮显示的正确数跟随最后一次保留的模型。平滑版按原方案使用总正确数和分数差。独立开发集的选择程序一直按汽车、猫、狗的正确编号统计。训练程序（../../../../02_验证与工具/tools/train_truck_accuracy_constrained.py） · 严格投影程序（../../../../02_验证与工具/tools/train_truck_diverse_strict.py） · 开发集选择（../../../../02_验证与工具/tools/select_truck_sources.py）

两版沿用原数据及各自原随机种子，分别训练 3 轮、每轮 40 批。2,304 张训练检查图的初始总正确数为 986，其中汽车 201、猫 69、狗 78。严格版仍有 119 批被撤销，结束时为 997；开发 CIFAR-10 从 2,442 降到 2,427，CIFAR-10.2 从 976 降到 955，STL-10 从 470 降到 469。平滑版接受了全部 120 批，结束时为 1,037；导出的卷积整数参数和分类头各数组与原平滑版相同。两版均在开发集淘汰。严格版训练（training_review/exact_training.csv） · 严格版开发（training_review/exact_development.csv） · 平滑版训练（training_review/smooth_training.csv） · 平滑版开发（training_review/smooth_development.csv）

原有四组模型在 333 张上的十类分数经电脑重新计算，各有 3,330 个整数与存档板端输出一致。下表使用现用 12×12 车型对照权重；只比较车与卡车分数时，同分取汽车。多数类一律取汽车。

| 图源 | 汽车 / 卡车 | 十类正确 | 汽车和卡车互判 | 判成其余八类 | 只比两类正确 | 多数类正确 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIO-TCD | 54 / 54 | 3 | 1 | 104 | 64 / 108 | 54 / 108 |
| TrafficNight | 133 / 92 | 10 | 3 | 212 | 86 / 225 | 133 / 225 |
| 合计 | 187 / 146 | 13 | 4 | 316 | 150 / 333 | 187 / 333 |

逐图整数分数（board_baseline_holdout.csv） · 分图源原始计数（holdout_summary.csv）

另用 864 张 MIO 训练图和 138 张 TrafficNight 训练图，在冻结的 12×12 两层卷积后，给现有 128 个池化特征拟合一组有符号 8 位权重和一个 32 位偏置。两来源的汽车、卡车在拟合时各占四分之一，固定正则系数 0.1。开发集使用未增强的普通取景，零分取汽车。训练与开发只读取各自的文件。

| 开发集 | 原汽车 / 卡车分数二选一 | 新分类头 | 两类召回率平均 | 一律猜汽车 |
| --- | --- | --- | --- | --- |
| MIO，108 张 | 汽车 30/54，卡车 35/54 | 汽车 35/54，卡车 42/54 | 60.19% → 71.30% | 54/108 |
| TrafficNight，74 张 | 汽车 14/44，卡车 21/30 | 汽车 34/44，卡车 14/30 | 50.91% → 61.97% | 44/74 |

合计从 100/182 提高到 125/182。多认对的 25 张全来自汽车，两个来源的卡车正确数合计仍为 56。该分类头目前只在电脑上的整数推理开发集使用。下一步按夜间原图、车辆框和日期拆开检查，并加入空框和非车辆框。拟合与复算程序（vehicle_readout.py） · 开发集逐类结果（training_review/vehicle_readout_dev.csv） · 整数分类头（training_review/vehicle_readout.npz）

在源码根目录执行下列命令即可复现。训练复核命令包含原随机种子以及各数据文件的本机相对位置。

```powershell
$study = '03_实验与结果/results/bench/image_truck_diverse_20261205'
& "./$study/replay_accuracy.ps1" -Mode exact -OutputDirectory E:/codexproject/epv32_vehicle_repeat
& "./$study/replay_accuracy.ps1" -Mode smooth -OutputDirectory E:/codexproject/epv32_vehicle_repeat
python -B "$study/vehicle_readout.py" --out E:/codexproject/epv32_vehicle_readout
```

## 数据

| 来源 | train | dev | holdout | 划分方式 |
| --- | ---: | ---: | ---: | --- |
| MIO-TCD | 864（432/432） | 108（54/54） | 108（54/54） | photo 稳定哈希，汽车/卡车各 80/10/10 |
| TrafficNight | 138（95/43） | 74（44/30） | 225（133/92） | 原日期隔离，仅 TrafficNight 的 marked 单视图 |

A2D2 没有新的可标注 2018 sequence；FishEye8K 只剩 1 台未评估相机、30 张图；KITTI 严格规则下 Truck 样本不足。本轮不为凑数放宽规则。数据与去重清单（data_manifest.md）

## 加强来源保留

- 每批 75% 为 CIFAR-10、CIFAR-10.2、STL-10、COCO、COCO 新 truck、BDD、VisDrone、UAVDT、DroneVehicle 回放，25% 为 MIO/TrafficNight。
- 保留来源使用更高基线蒸馏权重；冻结第一层卷积和 BatchNorm 统计，只训练第二层卷积与分类头。
- 汽车分类行每步恢复为基线参数，两个候选的汽车行均与基线逐项相同。汽车行核对（car_row_check.txt）
- 对比普通更新与 A-GEM 风格梯度投影。投影模式在 200 批中修正 149 批，最大正向投影小于 8.2×10⁻⁶。训练记录（train_projected.txt）

## 开发集结果

| 来源 | 基线 | 普通更新 | 梯度投影 |
| --- | ---: | ---: | ---: |
| CIFAR-10 / 4,000 | 2,442 | 2,264 | 2,310 |
| CIFAR-10.2 / 2,000 | 976 | 889 | 898 |
| STL-10 / 900 | 470 | 426 | 430 |
| COCO / 450 | 171 | 172 | 170 |
| COCO 新 truck / 512 | 201 | 284 | 278 |
| BDD / 240 | 27 | 57 | 56 |
| VisDrone / 140 | 35 | 67 | 67 |
| UAVDT / 85 | 28 | 46 | 44 |
| MIO / 108 | 5 | 11 | 10 |
| TrafficNight / 74 | 0 | 6 | 6 |

梯度投影比普通更新更好保留 CIFAR-10、CIFAR-10.2 和 STL-10，但总体仍明显退步。MIO 卡车在普通/投影候选中分别 +2/+1，TrafficNight 卡车均 +4；两类新来源都没有通过保留来源硬门。逐候选开发结果（development_summary.csv）

## 最终独立留出实板

冻结投影候选后，只在 MIO 108 张和 TrafficNight 225 张上各评估一次。PYNQ-Z2 为 30.303 MHz，同一 FPGA 配置、同一 12×12 单遍入口。

| 留出 | 基线 | 候选 | 改对 / 改错 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| MIO 汽车 | 1 / 54 | 9 / 54 | 8 / 0 | +8 |
| MIO 卡车 | 2 / 54 | 7 / 54 | 5 / 0 | +5 |
| TrafficNight 汽车 | 3 / 133 | 10 / 133 | 7 / 0 | +7 |
| TrafficNight 卡车 | 7 / 92 | 9 / 92 | 3 / 1 | +2 |
| **合计** | **13 / 333** | **35 / 333** | **23 / 1** | **+22** |

新数据确实改善了固定相机和夜间分布：汽车 +15、卡车 +7，只有 1 张原本正确的图片改错。但历史 23,645 张回归图上，候选由 **12,863 降到 12,229**，少 634 张；CIFAR-10、CIFAR-10.1、CIFAR-10.2、STL-10、Open Images validation、CINIC-10 均退步。留出汇总（holdout_summary.csv） · 历史回归（board_by_source.csv）

候选和基线的板端分数均与电脑整数参考逐项相同。整数核对（board_integer_check.txt）

## 严格约束复验

进一步把保留来源回放提高到 90%，新来源损失权重降到 0.25，第二层卷积/分类头学习率降到 0.00008/0.00020，并将投影改为 12 轮循环、仍不正增量就回退整步。严格方案（plan_strict.md） · 训练记录（train_strict.txt）

| 来源 | 基线 | 上一轮投影 | 90% 回放严格投影 |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 2,442 | 2,310 | 2,350 |
| CIFAR-10.2 | 976 | 898 | 915 |
| STL-10 | 470 | 430 | 431 |
| COCO | 171 | 170 | 166 |
| COCO 新 truck | 201 | 278 | 271 |
| BDD | 27 | 56 | 46 |
| VisDrone | 35 | 67 | 55 |
| UAVDT | 28 | 44 | 41 |
| MIO | 5 | 10 | 10 |
| TrafficNight | 0 | 6 | 4 |

严格约束改善了 CIFAR-10、CIFAR-10.2、STL-10，但其他保留来源仍退步，开发门继续失败。第 3 轮汽车行与基线逐项相同。汽车行核对（car_row_strict_check.txt）

冻结后的实板结果：

- 新留出 13→28 / 333，汽车 +8、卡车 +7；MIO +11、TrafficNight +4，只有 1 张改错。留出汇总（strict_holdout_summary.csv）
- 历史回归 12,863→12,429，少 434 张，比上一轮投影候选少退 200 张，但仍不合格。逐来源回归（strict_board/board_by_source.csv）
- 板端分数与整数参考逐项相同。整数核对（board_strict_integer_check.txt）

## 实际正确数约束与 L2-SP 复验

原实验固定 2,304 张保留来源图片用于逐步检查，训练采样排除了这些图片。严格版当时检查总正确数、各来源正确数以及汽车、鸟、猫三类，并加入 L2-SP 参数正则。目标类别与实现的差异及重训结果见本页开头。原方案（plan_accuracy.md）

- 严格正确数门：120 批中 119 批被回滚，第 1 轮与基线开发结果完全相同，但没有卡车收益。
- smooth 门：允许总正确数最多少 2，要求“正确数 + 0.05×截断真实类 margin 之和”不退步。训练审计总正确数由 986 提高到 1,037，但开发集 CIFAR-10 2,333、CIFAR-10.2 903、STL-10 427，仍退步。训练记录（train_accuracy_smooth.txt）

冻结 smooth 候选后的实板结果：

- 新留出 13→30 / 333，汽车 +10、卡车 +7；MIO +13、TrafficNight +4，2 张改错。留出汇总（accuracy_smooth_holdout_summary.csv）
- 历史回归 12,863→12,306，少 557 张，仍不合格。逐来源回归（accuracy_smooth_board/board_by_source.csv）
- 板端分数与整数参考逐项相同。整数核对（board_accuracy_smooth_integer_check.txt）

训练审计集正确数提高并不能保证独立开发集不退步，因此该方向仍未达到采用条件。

## 决策与下一步

**不采用。** 多拍摄方式数据有效，但当前保留训练仍不足以消除来源退步。下一步应提高保留来源回放比例、降低新来源学习率，或把保留来源作为硬约束逐批投影；在新留出上继续只看已冻结候选，不反复调参。

## 复跑

```powershell
python -B 02_验证与工具/tools/prepare_diverse_truck_splits.py
python -B 02_验证与工具/tools/prepare_a2d2_diverse.py --help
python -B 02_验证与工具/tools/train_truck_diverse_retained.py --help
python -B 02_验证与工具/tools/select_truck_diverse_retained.py --help
```

候选构建使用 `-ImageHighBundle 03_实验与结果/results/bench/image_truck_diverse_20261205/selection_projected/best_constrained`，并加 `-ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks`。构建日志（build_candidate.txt）
