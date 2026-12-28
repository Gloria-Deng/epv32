# 第 1 天：道路照片分组、历史对照与坐标复核

本日完成现有 MIO-TCD 和 TrafficNight 数据的逐图清单、完整车辆标注、按日期和帧序列的分组检查、历史 333 / 182 目标登记、重复图片检查和数据缺口记录。38 项回读核验全部通过，1,354 张原图的尺寸与内容哈希均与清单一致。

## 先看结论

1. 当前没有未使用的独立夜间拍摄组可作最终评估。TrafficNight 的 7 个日期已全部用于训练、开发或历史留出；唯一额外本地照片来自 2023-10-29 训练日期，不能充当最终组。
2. 当前没有已确认无车夜景。274 份 TrafficNight 随图 JSON 全部含车辆；MIO 当前 1,080 张都是按车辆框选出的正样本，且昼夜未知。
3. MIO 只能核实到照片。文件名、官方标注和本地材料没有可靠摄像头、日期或视频序列；EXIF、comment、XMP 均为空。
4. TrafficNight 的随图 JSON 提供完整车辆多边形标注，共 5,130 个对象。原 `photos.csv` 的 437 行只是每张最多一个汽车和一个卡车的注册目标，不是完整标注数。
5. 发现 TrafficNight 历史像素框坐标错误：`photos.csv` 使用中央正方形归一化坐标，旧清单直接乘整图宽高，导致横向位置和框宽偏差。正确还原后，437 个注册目标全部与随图 JSON 对象逐一对应。
6. MIO 文件名划分没有照片 ID 重复，但图片字节存在重复：13 对相同图片，其中 5 对跨训练与开发 / 历史留出。建议从新训练中排除这 13 张训练侧副本，保留原有开发和历史组。

## 逐图清单

| 文件 | 内容 |
|---|---|
| frames.csv（frames.csv） | 1,354 张照片的用途、原始分组、日期、帧序列、原图尺寸、内容哈希、标注完整性和建议用途 |
| targets.csv（targets.csv） | 1,517 个注册目标；含正确原图框、TrafficNight 旧坐标 `historical_*` 和 JSON 对象编号 |
| annotations.csv（annotations.csv） | 8,856 个完整车辆对象；MIO 官方框与 TrafficNight JSON 多边形轴对齐框 |
| group_counts.csv（group_counts.csv） | 按来源、原分组和日期复算照片、注册目标、完整汽车 / 卡车 / 其他车辆对象数 |
| recommended_group_counts.csv（recommended_group_counts.csv） | 排除重复图片后的建议用途计数 |
| duplicate_exclusions.csv（duplicate_exclusions.csv） | 13 张建议退出新训练的重复图片及保留对象 |
| sequences.csv（sequences.csv） | 帧序列与分组关系；MIO 的未知序列明确标为未核实 |
| manifest.json（manifest.json） | 输入文件哈希、总计数、历史集合、重复项、坐标修正和数据缺口 |
| verification.json（verification.json） | 38 项回读核验结果，全部通过 |
| other_sources_audit.md（other_sources_audit.md） | A2D2、FishEye8K、KITTI、BDD100K、VisDrone、UAVDT、DroneVehicle 的可用性审计 |

`frames.csv` 的 `original_split` 保留原分组，`purpose` 说明训练、开发、历史参考或同训练日期未分配照片，`recommended_role` 给出去重后的建议。`targets.csv` 的 `left/top/width/height` 一律是当前 JPEG 的正确原图坐标。TrafficNight 还有两套旧口径：独立复验表实际消费的中央正方形归一化值，以及 `historical_left/historical_top/historical_width/historical_height` 记录的旧像素化值。精确复现旧验证程序必须使用独立复验表的原始值，不能使用 `historical_*`；MIO 三套坐标相同。

## 分组计数

### 注册目标

| 来源 | 原分组 | 日期 | 照片 | 注册目标 | 汽车 | 卡车 |
|---|---|---|---:|---:|---:|---:|
| MIO | train | unknown | 864 | 864 | 432 | 432 |
| MIO | dev | unknown | 108 | 108 | 54 | 54 |
| MIO | holdout | unknown | 108 | 108 | 54 | 54 |
| TrafficNight | train | 2023-10-26 | 32 | 41 | 32 | 9 |
| TrafficNight | train | 2023-10-29 | 64 | 97 | 63 | 34 |
| TrafficNight | dev | 2023-10-27 | 10 | 15 | 10 | 5 |
| TrafficNight | dev | 2023-11-01 | 34 | 59 | 34 | 25 |
| TrafficNight | holdout | 2023-10-28 | 50 | 80 | 50 | 30 |
| TrafficNight | holdout | 2023-10-31 | 45 | 70 | 45 | 25 |
| TrafficNight | holdout | 2023-11-02 | 38 | 75 | 38 | 37 |
| TrafficNight | unassigned | 2023-10-29 | 1 | 0 | 0 | 0 |
| 合计 | | | 1,354 | 1,517 | 812 | 705 |

### 完整标注对象

| 来源 | 照片 | 全部对象 | 汽车 | 卡车 | 其他车辆 | 越过图像边界 |
|---|---:|---:|---:|---:|---:|---:|
| MIO | 1,080 | 3,726 | 2,309 | 688 | 729 | 0 |
| TrafficNight | 274 | 5,130 | 3,125 | 329 | 1,676 | 38 |
| 合计 | 1,354 | 8,856 | 5,434 | 1,017 | 2,405 | 38 |

TrafficNight 的其他车辆包括 Tractor、Buses、Semi-Trailers 和 Empty Semi-Trailers。38 个越过图像边界的 JSON 对象保留原坐标并标记 `inside_image=0`，训练前应裁剪或排除，不能直接当作完整框。

## 历史 333 / 182

- 333 个历史目标恰好是 MIO holdout 的 108 个目标加 TrafficNight holdout 的 225 个目标，共 241 张照片。
- 182 个独立复验目标恰好是 MIO dev 的 108 个目标加 TrafficNight dev 的 74 个目标，共 152 张照片。
- 两批按来源加照片名的交集为 0。
- 333 与 182 保留为历史对照，不作为新的最终评估集。

## 重复图片

MIO 的 864 / 108 / 108 照片文件名互不重复，但内容哈希发现 13 对相同图片：

- 2 对在 train 与 dev 之间；
- 3 对在 train 与 holdout 之间；
- 8 对均在 train 内部。

去重时优先保留开发和历史组，训练侧排除 13 张。建议训练集由此前的 MIO 864 张降为 851 张，其中汽车 432、卡车 419；TrafficNight 训练照片仍为 96 张、注册目标 138 个。两组合计建议训练照片 947 张、注册目标 989 个。完整排除名单见 duplicate_exclusions.csv（duplicate_exclusions.csv）。

## TrafficNight 坐标修正

原生成程序 `traffic_night.py` 把 JSON 像素框转换到中央正方形归一化坐标：

```text
x_square = (x_json - (json_width - span) / 2) / span
y_square = (y_json - (json_height - span) / 2) / span
w_square = w_json / span
h_square = h_json / span
span = min(json_width, json_height)
```

旧清单直接计算 `x_square * jpeg_width`，既没有反归一化，也没有处理 JSON 画布与 JPEG 尺寸不同的情况。正确计算为：

```text
x_jpeg = (x_square * span + (json_width - span) / 2) * jpeg_width / json_width
y_jpeg = (y_square * span + (json_height - span) / 2) * jpeg_height / json_height
w_jpeg = w_square * span * jpeg_width / json_width
h_jpeg = h_square * span * jpeg_height / json_height
```

437 个注册目标全部精确匹配一个同类别 JSON 对象。8 张照片的 JSON 画布尺寸与 JPEG 不同，也必须按各自尺寸缩放。

正确 JSON 对象框为绿色，旧清单框为红色（review/coordinate_example_1.jpg）

这张图中红框落在左侧深色车，绿框才是注册目标对应的右侧白车。其余示例见 review/examples.csv（review/examples.csv） 和 `review/coordinate_example_2.jpg`、`review/coordinate_example_3.jpg`。

这项修正不改变已归档的 333 / 182 历史数字，但说明后续第 5 天重做紧裁和取景时，不能继续把旧 TrafficNight 像素框当作准确人工框。第 2 天进一步查明，旧验证程序实际直接把复验表中的归一化值当作像素，并没有使用 `historical_*`。因此第 2 天同时保留三套坐标：旧程序实际输入、旧像素化框、正确 JSON 原图框。新的定位、训练和最终评估使用正确坐标。

## 数据缺口与下一步

- 独立夜间最终组：0 组。需要新的日期或新的拍摄序列，并与现有 7 个日期隔离。
- 已确认无车夜景：0 张。需要完整标注并明确车辆数为 0 的原图。
- MIO 摄像头、日期、序列：无法从现有材料核实，只能按照片和图片内容去重。
- TrafficNight 原始视频 ID：本地清单没有，只能确认日期和帧号不跨组。
- BDD100K、VisDrone、UAVDT、DroneVehicle 还有未使用标注，但多数原图不在本地，或不能逐帧确认夜间；详见 other_sources_audit.md（other_sources_audit.md）。

因此第 1 天不把任何旧组改名为最终评估组，也不把无标注帧当作负样本。第 2 天先用正确坐标建立逐目标损失表，同时保留旧坐标复现 32 / 10；在取得新拍摄组前，道路采用决定继续留待第 7 天以后。

## 复算命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/night_road_next10/day1_data_split/prepare_manifest.py
python -B 03_实验与结果/results/bench/night_road_next10/day1_data_split/verify_manifest.py
python -B 03_实验与结果/results/bench/night_road_next10/day1_data_split/render_coordinate_review.py
```

原始数据默认从 `G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar` 和 `E:/codexproject/epv32_night_vehicle_20261205/traffic` 读取。可通过 `EPV32_DATA_ROOT` 与 `EPV32_TRAFFIC_DIR` 覆盖。
