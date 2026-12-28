# 车辆评估分组与定位框审计

本页只审计已有本地评估表，不训练模型、不选择阈值，也不把低置信度框冒充已核实负样本。

## 独立分组

| 来源 | 划分 | 分组方式 | 标注框/图 | 独立组 | 单组 | 汽车 | 卡车 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A2D2 | evaluation | sequence | 329 | 18 | 0 | 193 | 136 |
| AAU | evaluation | sequence | 182 | 13 | 0 | 128 | 54 |
| BDD100K | development | video | 240 | 240 | 240 | 120 | 120 |
| BDD100K | holdout | video | 292 | 292 | 292 | 180 | 112 |
| BDD100K-fresh | holdout | video | 93 | 93 | 93 | 80 | 13 |
| IRUVD | evaluation | photo_video_unknown | 107 | 107 | 107 | 76 | 31 |
| MIO-TCD | dev | photo_camera_unknown | 108 | 108 | 108 | 54 | 54 |
| MIO-TCD | holdout | photo_camera_unknown | 108 | 108 | 108 | 54 | 54 |
| MIO-TCD | train | photo_camera_unknown | 864 | 864 | 864 | 432 | 432 |
| Tallinn | evaluation | sequence | 65 | 55 | 45 | 45 | 20 |
| TrafficNight | development | date_frame | 74 | 44 | 14 | 44 | 30 |
| TrafficNight | held | date_frame | 225 | 133 | 41 | 133 | 92 |
| TrafficNight | training | date_frame | 138 | 96 | 54 | 95 | 43 |

MIO-TCD 只有照片名，没有相机或视频编号，因此只能按照片分组，不能声称相机独立。IRUVD 同样没有视频组信息。
TrafficNight 按日期与帧分组；同一帧的多个车辆框不会重复计作独立拍摄。AAU、Tallinn、A2D2 和 BDD100K 按已有 sequence/video 字段分组。

## 实际定位器输出

既有 YOLOX 逐图表共 621 行。选中框与主车标注框交并比低于 0.5 的候选共 57 个，已列入 `locator_box_candidates.csv`，仍需人工复核。

| 来源 | 实际裁取 | 回退普通取景 | 低重叠候选 |
| --- | ---: | ---: | ---: |
| a2d2 | 313 | 16 | 26 |
| bdd_held | 235 | 57 | 31 |

当前没有带人工核实的空框或非车辆框标签，故 `verified_empty_boxes=0`、`verified_nonvehicle_boxes=0`。下一步应从新拍摄组中人工标注这些负样本，再把相邻帧和同车连续框放入同一组；不得用模型自己的低置信度框代替真值。

## 12 月 6 日按正式航拍入口复算

在 285 帧中核对了 407 个车辆标注。TrafficNight 的开发和留出部分合计 299 框，另有 MIO-TCD 留出的 108 框。按帧只调用一次 YOLOX，按框统计目标命中。命中要求选中框与本车标注框交并比至少为 0.5，并与重叠最大的已标注车辆类别一致。

| 评估组 | 帧 | 标注框 | 正式航拍取景命中 | 旧全图取景命中 |
| --- | ---: | ---: | ---: | ---: |
| TrafficNight 留出 | 133 | 225 | 5（2.2%） | 5（2.2%） |
| TrafficNight 开发 | 44 | 74 | 5（6.8%） | 4（5.4%） |
| MIO-TCD 留出 | 108 | 108 | 15（13.9%） | 27（25.0%） |

正式航拍入口在中心区域找车，分数达到 0.20 才按框取景。135 帧没有候选框，另有 70 帧低于裁剪要求，共 205/285 帧使用整图，80 帧使用车辆框。旧全图方式有 59 帧没有候选框。这里的 285 帧都有车辆标注，真正无车画面的误报率仍需另测。航拍逐框结果（aerial_locator.csv） · 按组汇总（aerial_locator_summary.csv） · 全图方式逐框结果（locator_run_20261206.csv）

从工程目录运行以下两条命令即可重建分组和正式取景结果。比较旧全图方式时，在第二条命令末尾加 `--framing full`。复算使用 E 盘现有的 TrafficNight 原图和 MIO-TCD 官方归档。

```powershell
python -B 02_验证与工具/tools/audit_vehicle_eval_groups.py
python -B 03_实验与结果/results/bench/image_vehicle_eval_groups_20261205/run_locator_20261206.py --framing aerial
```
