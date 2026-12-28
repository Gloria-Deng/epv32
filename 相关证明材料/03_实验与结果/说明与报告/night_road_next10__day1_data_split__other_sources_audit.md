# 其他道路与夜间数据来源审计

本页记录第 1 天对现有带标注数据的只读核对。 “本地有图”指实际图片字节已存在； “未使用”指未出现在本次扫描的现有训练、开发、评估清单中。只有元数据或归档索引、没有本地原图的，不计入可直接训练数据。

| 来源 | 本地原图情况 | 未使用标注情况 | 夜间可用性 | 第 1 天结论 |
|---|---|---|---|---|
| A2D2 | 现有 329 张已覆盖全部 18 个可标注 2018 sequence | 没有新的 2018 sequence | 不能据现有材料确认新夜间组 | 不新增 |
| FishEye8K | 本地 186 张训练相机 PNG 均已使用；camera12 的 30 张原图不在本地 | 元数据剩余 7,709 张，其中 N 时段 1,836 张；唯一未用相机 camera12 仅 30 张且全为下午 | 未用相机不是夜间 | 不新增 |
| KITTI | 本地缓存 110 张，105 张进入划分 | 实际划分中 Car 102、Truck 3；另 5 张缓存图没有对应对象行 | 标注没有时段字段 | 卡车样本不足，不能作夜间组 |
| BDD100K | 本地实际原图 1,665 张，全部已使用 | val 元数据剩余 9,615 张，其中夜间道路 3,745 张；3,687 张有车辆检测，58 张无车辆检测 | 元数据可筛夜间，但未用原图字节不在本地 | 可作后续下载候选；58 张无检测不能直接当无车真值 |
| VisDrone | 三个 DET 归档有未用图片 7,481 张，其中 7,084 张含 Car 或 Truck | train 5,618 / 5,310，val 364 / 334，test-dev 1,499 / 1,440（未用 / 含 Car 或 Truck） | DET 没有时段字段；两段夜景 MOT 共 528 帧均有车辆，本地缓存 38 张，其中 2 张未用 | 可补充道路正样本，不能据此建立独立夜间最终组 |
| UAVDT | 本地索引覆盖 11,489 个夜间标注帧，但实际缓存 302 帧，其中 11 帧未用 | 13 个夜间 group 共 11,489 帧，已用 291，未用 11,198，均含 Car 或 Truck | 官方属性可确认夜间 | 有少量本地未用夜间正样本；多数只有索引，原图需另取 |
| DroneVehicle | 本地实际原图 216 + 103 张，全部已使用 | test 剩余 8,764 张，其中 8,314 张含 car/truck；val 剩余 1,366 张，其中 1,296 张含 car/truck | 样本含白天和夜间，但当前清单没有逐帧时段字段 | 可作后续下载候选，不能逐张确认夜间 |

## 无车夜景

当前没有已确认的无车夜景。TrafficNight 本地 274 份随图 JSON 全部含车辆形状；MIO 当前 1,080 张是按车辆框选出的正样本且时段未知。BDD 的 58 张夜间道路无车辆检测、DroneVehicle 的无标注图片，以及未出现在标注文件中的帧，都不能直接认定为无车图。

后续需要新采集或人工逐图确认完整车辆数为 0 的夜间原图。不能通过删除车辆标注行制造负样本。

## 原始依据

- `03_实验与结果/results/bench/image_balanced_training_20261205/a2d2_photos.csv`
- `E:/codexproject/epv32_road_views_20261205/fisheye-samples.json`
- `03_实验与结果/results/bench/image_subject_detail_20261205/fisheye_photos.csv`
- `E:/codexproject/epv32_kitti_truck_sources_20261205/partitions.csv`
- `E:/codexproject/epv32_road_views_20261205/bdd-samples.json`
- `03_实验与结果/results/bench/image_domain_train_20261205/partitions.csv`
- `G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/visdrone-train.zip`
- `G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-val.zip`
- `G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-test-dev.zip`
- `E:/codexproject/epv32_aerial_vehicle_20261205/uavdt-attributes.zip`
- `G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip`
- `E:/codexproject/epv32_oblique_vehicles_20261205/drone_test_rgb.json`
- `E:/codexproject/epv32_oblique_vehicles_20261205/drone_val_rgb.json`
