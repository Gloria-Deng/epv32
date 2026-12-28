# 扩充独立卡车训练来源

本轮加入新的 COCO train car/truck、BDD100K、VisDrone、UAVDT 和 DroneVehicle 数据，直接重训卷积与分类头，不再做分类行插值。严格开发门和最终独立留出均未找到可采用候选，**默认与现有可选权重保持不变**。

## 数据与划分

| 来源 | 训练 | 开发 | 说明 |
| --- | ---: | ---: | --- |
| COCO train 新 car/truck | 1,024 | 512 | 512/512 训练，256/256 开发；另有 512 张最终留出 |
| BDD100K | 1,040 | 240 | 官方 train/val 分离，photo/group 无交叠 |
| VisDrone | 713 | 140 | 按序列 group 划分 |
| UAVDT | 75 | 85 | 训练剔除 M1304/M1306，避免历史预留录像泄漏 |
| DroneVehicle validation | 103 | — | 辅助难正例，不单独设开发门 |

COCO 新划分累计排除 5,108 个历史 ID/源图，train/dev/holdout 的 ID、Flickr 源图和像素完全重复均为 0。KITTI 严格规则下 Truck 总量不足，未作为训练来源。数据与去重清单（data_manifest.md）

## 训练与硬门

- 主起点 `vehicle_selected`，对照起点 `formal12`；汽车分类行重置为现役参数并冻结。
- 12×12 单遍，直接导出第 3/6 轮；保守配方冻结第一层卷积、降低学习率并加强基线蒸馏。
- 开发门要求 CIFAR-10、CIFAR-10.2、STL-10、COCO 总体以及汽车/猫/狗不退步；COCO 新划分、BDD、VisDrone、UAVDT 的总体与卡车不退步，且至少一个车辆开发来源卡车严格提高。
- 直接候选全部失败后，只对完整模型做 WiSE-FT 插值，从未对分类行插值；细网格也没有通过硬门。各方法汇总（development_summary.csv）

| 开发来源 | 基线 | 保守候选 | 精确冻结汽车行候选 |
| --- | ---: | ---: | ---: |
| CIFAR-10 / 4,000 | 2,442 | 2,343 | 2,338 |
| CIFAR-10.2 / 2,000 | 976 | 914 | 910 |
| STL-10 / 900 | 470 | 436 | 429 |
| COCO / 450 | 171 | 159 | 163 |
| COCO 新 car/truck / 512 | 202 | 264 | 265 |
| BDD100K / 240 | 26 | 58 | 58 |
| VisDrone / 140 | 35 | 77 | 75 |
| UAVDT / 85 | 27 | 48 | 48 |

保守候选在 BDD 开发集卡车 +12、COCO 新划分卡车 +1，但 CIFAR-10 少 99 张、CIFAR-10.2 少 62 张。精确冻结汽车行后仍失败。早期训练还发现 AdamW 权重衰减会改动冻结的汽车行，已在每步恢复汽车行并复验；该修复后的候选仍未通过开发门。汽车行核对（car_row_fixed_check.txt）

## 冻结诊断候选的实板结果

最接近的保守候选在开发门失败后即冻结，只用于确认性实板，不再调参。PYNQ-Z2 为 30.303 MHz，候选与基线使用同一 FPGA 配置和 12×12 单遍入口。

### 历史回归

23,645 张历史回归图上，候选由 **12,863 降到 12,344**，少 519 张。CIFAR-10、CIFAR-10.1、CIFAR-10.2、STL-10、COCO、Open Images validation、CINIC-10 均退步，只有 Open Images test 多 6 张。逐来源（board_by_source.csv） · 逐类（board_by_class.csv）

### 全新 COCO holdout

| 类别 | 基线 | 候选 | 改对 / 改错 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 汽车 | 96 / 256 | 146 / 256 | 50 / 0 | +50 |
| 卡车 | 102 / 256 | 94 / 256 | 15 / 23 | −8 |
| **总体** | **198 / 512** | **240 / 512** | **65 / 23** | **+42** |

新留出总体提高来自汽车；卡车反而少 8 张，未达到本轮目标。候选与基线的板端分数均与电脑整数参考逐项相同。留出汇总（holdout_summary.csv） · 整数核对（board_integer_check.txt）

## 决策

**不采用。** 扩充来源确实提高了部分车辆开发集，但代价是保留来源明显退步；最终独立留出的收益也来自汽车而非卡车。当前数据和训练配方不能证明安全提升。后续需要继续扩大真正不同的卡车拍摄来源，并采用更强的来源保留训练，而不是继续微调分类头或做小幅插值。

## 复跑

```powershell
python -B 02_验证与工具/tools/prepare_coco_truck_sources.py --help
python -B 02_验证与工具/tools/prepare_kitti_truck_sources.py --help
python -B 02_验证与工具/tools/train_truck_sources.py --help
python -B 02_验证与工具/tools/select_truck_sources.py --help
python -B 02_验证与工具/tools/interpolate_truck_sources.py --help
python -B 02_验证与工具/tools/reexport_truck_basecal.py --help
```

候选构建使用 `-ImageHighBundle 03_实验与结果/results/bench/image_truck_sources_20261205/selection_conservative/best_constrained`，并加 `-ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks`。构建日志（build_candidate.txt）
