# 扩充卡车训练来源清单

## 来源与划分

| 来源 | 训练 | 开发 | 最终留出 | 分组口径 |
| --- | ---: | ---: | ---: | --- |
| COCO train2017 新 car/truck | 1,024（512/512） | 512（256/256） | 512（256/256） | image ID + Flickr 源图 ID |
| BDD100K | 1,040（520/520） | 240（120/120） | 沿用历史 holdout 292 作回归 | 官方 train/val + photo ID；无真实 drive ID |
| VisDrone | 713（470/243） | 140（125/15） | 历史官方 test 作回归 | 序列 group |
| UAVDT | 75（58/17） | 85（75/10） | 历史官方 test 作回归 | 录像 group；训练已剔除 M1304/M1306 |
| DroneVehicle validation | 103（50/53） | 不单独设门 | 官方 test 作回归 | 辅助难正例，仅训练 |

KITTI 严格规则下全训练集只有 Car 1,439、Truck 173；排除既往评估的 58 个 drive 后仅 Car 108、Truck 4，无法作为卡车训练来源，未放宽规则凑数。

## 去重与泄漏审计

- COCO 新划分累计排除 5,108 个历史 ID/源图；train/dev/holdout 的 ID、Flickr 源图交集均为 0，像素完全重复为 0。
- BDD train/dev 与历史 holdout 的 photo/group 交集为 0，缩略图/镜像相似度 ≥0.995 为 0；但 BDD group 是文件名前缀，不是真实 drive，不能宣称 drive 级隔离。
- VisDrone train/dev 的序列 group 交集为 0，近重复为 0。
- UAVDT 原始 train 含 M1304/M1306，共 17 条与历史预留录像完全相同；本轮训练已剔除，安全子集 75 张与 dev/fresh/test 无交叠。
- DroneVehicle validation 与官方 test 未发现同图或近重复；`frames_xxxxx` 是人为分箱，不是真实序列。

## 文件

- [COCO train 清单](coco_truck_train_manifest.csv)
- [COCO dev 清单](coco_truck_dev_manifest.csv)
- [COCO holdout 清单](coco_truck_holdout_manifest.csv)
- [COCO 审计](coco_truck_sources_audit.json)

原始 NPZ 位于 `E:/codexproject/epv32_coco_truck_sources_20261205/`，不随工程包分发。
