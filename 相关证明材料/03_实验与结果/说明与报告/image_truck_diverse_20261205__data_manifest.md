# 多拍摄方式卡车数据清单

## MIO-TCD 固定交通相机

按 photo 文件名的 SHA-256 稳定哈希，在汽车和卡车内部分别做 80/10/10 划分：

| 划分 | 汽车 | 卡车 | 合计 |
| --- | ---: | ---: | ---: |
| train | 432 | 432 | 864 |
| dev | 54 | 54 | 108 |
| holdout | 54 | 54 | 108 |

`images` 为普通中心取景，`closeups` 为标注框取景；同一 photo 只出现在一个划分。

## TrafficNight 真实夜间

只保留 `source == TrafficNight` 且 `mode == marked` 的每个车辆框，沿用原日期隔离：

| 划分 | 汽车 | 卡车 | 合计 | 日期 |
| --- | ---: | ---: | ---: | --- |
| train | 95 | 43 | 138 | 2023-10-26、2023-10-29 |
| dev | 44 | 30 | 74 | 2023-10-27、2023-11-01 |
| holdout | 133 | 92 | 225 | 2023-10-28、2023-10-31、2023-11-02 |

原 held 目录中的 UAVDT、Iraq、VisDrone 行已全部排除。

## 其他来源审计

- A2D2 可标注的 2018 sequence 恰好 18 个，均已用于既往评估；没有新的可标注 sequence，本轮不使用。
- FishEye8K 的 train 相机中 13 台已用于既往评估，唯一未用相机只有 30 张，规模不足，本轮不使用。
- KITTI 严格规则下可用 Truck 太少，本轮不使用。

## 文件

- [MIO 行级划分](mio_splits.csv)
- [TrafficNight 行级划分](traffic_splits.csv)
- [审计](audit.json)
- [Manifest](manifest.json)

原始 NPZ 位于 `E:/codexproject/epv32_diverse_truck_sources_20261205/`，不随工程包分发。
