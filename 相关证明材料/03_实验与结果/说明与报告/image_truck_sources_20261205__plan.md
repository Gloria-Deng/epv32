# 扩充独立卡车训练来源方案

本轮不再做分类行插值，直接加入新的真实卡车训练来源并重训卷积与分类头。

## 新增来源

- COCO train2017 中此前未使用的 car/truck 图像，按源图划分 train/dev/holdout。
- BDD100K 既有按片段划分的 training/development。
- VisDrone 既有按序列划分的 training/development。
- UAVDT 既有按录像划分的 train/dev；训练前剔除 M1304/M1306，避免与历史预留录像泄漏。
- DroneVehicle 官方 validation 的 103 张作为辅助难正例训练来源，不参与开发门统计。

KITTI 严格规则下可用的 Truck 总量不足，且排除既往评估 drive 后仅剩 4 张，因此本轮不把 KITTI 作为卡车训练来源，也不为凑数放宽规则。

## 训练口径

- 主起点：现役 `vehicle_selected`；第二起点：`formal12`，两者都把汽车分类行重置为现役参数并冻结。
- 12×12 单遍、相同卷积和四区分类结构；直接导出第 3、6 轮，不做分类行插值。
- 汽车样本使用更强保留损失。所有来源同时学习基线模型的软分数，减少其他类别退步。
- CIFAR-10、CIFAR-10.2、STL-10、COCO 作为保留来源；新车辆来源提高卡车与汽车权重。

## 开发集硬门

相对 `vehicle_selected`：

1. CIFAR-10、CIFAR-10.2、STL-10、COCO 总体正确数不退步；
2. 四个保留来源的汽车、猫、狗不退步；
3. COCO 新划分、BDD100K、VisDrone、UAVDT 的总体与卡车正确数不退步；
4. 至少一个独立车辆开发来源的卡车正确数严格提高。

## 最终留出

COCO 新 holdout 为主；此前第二轮 COCO 1,024 张作为通用回归。开发门通过并冻结后才读取最终留出。实板需同时核对分类分数、周期与整数参考。
