# 第 13 天：独立夜间拍摄序列与道路复算

## 结论

本轮冻结 12 个可确认未使用的官方序列、38 张评估图，其中 BDD100K MOT 2020 车载 8 序列 30 张，VisDrone2019 MOT 航拍 4 序列 8 张。BDD 组同时包含 14 张确认无车图和 16 张有车图，共 105 个官方车辆框；VisDrone 组为 8 张有车图、51 个官方车辆框。

VisDrone 没有可确认的夜间无车帧，航拍负样本缺口仍然存在。新序列全部只用于事后评估，没有参与训练、阈值选择或模型比较。原有 38 张回看组保持不变。

## 序列来源与独立性

### BDD100K MOT 2020

- 官方标签包 `box_track_labels_trainval.zip` 为 119,630,855 B，MD5 `6be40e0ca56a83ddeba2ed6bff50f9e6`，与官方一致。
- 共 1,600 个官方视频，其中 635 个夜间视频；617 个夜间视频与已扫描历史 videoId 零交集。
- 354 个夜间未用视频有官方卡车标注，64 个同时有官方无车辆帧，59 个同时有完全空标注帧。
- 夜间属性来自同 videoName 的官方检测标签，MOT 帧号和视频编号绑定，不再用 UUID 前缀推测序列。
- 冻结的 8 个序列为 `006bb043-fe4bbaf6`、`0096bcca-369281bd`、`0135988f-9fcccf88`、`015f23ad-5049df48`、`02bb67ae-8c3d61f8`、`02da8a10-630b1157`、`b1c81faa-3df17267`、`b255cd6c-0bdf0ac7`。

官方说明见 BDD100K 下载文档（https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst）。标签镜像为 mrhwl123/BDD100kMOT（https://huggingface.co/datasets/mrhwl123/BDD100kMOT），原图使用官方分片和 dronefreak/BDD100K-MOT（https://huggingface.co/datasets/dronefreak/BDD100K-MOT） 的逐文件镜像。

### VisDrone2019 MOT

- 80 个官方 MOT 标注文件全部取得，序列号保留官方 `uav#######_#####_v` 格式。
- 79 个序列完成早期审计后，最后 1 个标注也已补齐；当前本地 80/80 文件非空。
- 冻结的 4 个夜间序列为 `uav0000071_03240_v`、`uav0000072_04488_v`、`uav0000072_05448_v`、`uav0000072_06432_v`，与历史清单零交集。
- VisDrone 没有官方时段字段，夜间由首帧联系图和末段原图视觉确认。4 个序列均有官方车辆框，但没有可确认的夜间无车帧。

官方项目见 VisDrone-Dataset（https://github.com/VisDrone/VisDrone-Dataset），镜像为 huseyincavus/visdrone2019-mot（https://huggingface.co/datasets/huseyincavus/visdrone2019-mot）。

## 冻结数量

| 来源 | 视角 | 序列 | 图像 | 确认无车 | 有车 | 汽车框 | 卡车框 | 其他车辆框 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BDD100K MOT 2020 | 车载 | 8 | 30 | 14 | 16 | 76 | 26 | 3 |
| VisDrone2019 MOT | 航拍 | 4 | 8 | 0 | 8 | 38 | 2 | 11 |
| 合计 | 分开报告 | 12 | 38 | 14 | 24 | 114 | 28 | 14 |

逐序列数量见 sequence_manifest.csv（sequence_manifest.csv），逐图清单见 evaluation_manifest.csv（evaluation_manifest.csv），逐车标注见 annotations.csv（annotations.csv）。

## 原图复核

BDD 候选先按官方空车辆帧和卡车帧抽样，再逐张查看原图。最终清单中的空帧均确认夜间道路无可辨识车辆。雪夜序列 `b255cd6c-0bdf0ac7` 的第 9、23 帧置信度记为 medium：道路空旷，远处有灯点，但无法确认是车辆。`006bb043-fe4bbaf6` 的第 40 帧也再次放大确认为空路。

VisDrone 只冻结有官方车辆框且原图可见车辆的末段夜间帧，没有把无标注行当空标注。

复核记录见 review_decisions.csv（review_decisions.csv），BDD 联系图见 review_bdd_015f23ad-5049df48.jpg（review_bdd_015f23ad-5049df48.jpg） 等逐序列文件，VisDrone 联系图见 review_visdrone_night_positive.jpg（review_visdrone_night_positive.jpg）。

## 四组合道路复算

评估使用正式旧定位器、第 12 天修正定位器、正式十分类和 `road_small`，四种组合均读取同一批冻结图。没有训练或调参。

| 组合 | BDD 无车图原口径误报/14 | BDD 无车图新口径误报/14 | BDD 有车图选中且分对/105 | VisDrone 有车图选中且分对/51 |
|---|---:|---:|---:|---:|
| 正式定位＋正式分类 | 4 | 0 | 2 | 1 |
| 修正定位＋正式分类 | 5 | 0 | 3 | 2 |
| 正式定位＋道路分类 | 11 | 3 | 3 | 2 |
| 修正定位＋道路分类 | 11 | 3 | 5 | 2 |

修正定位配 `road_small` 在 BDD 有车图上比正式组合多分对 3 个目标，但无车图误报从 0 增加到 3，且航拍没有无车图可检验误报。道路候选仍不替换正式模型。

逐图结果 152 条、逐目标结果 624 条，见 evaluation/summary.md（evaluation/summary.md）、evaluation/per_image.csv（evaluation/per_image.csv） 和 evaluation/per_target.csv（evaluation/per_target.csv）。

## 历史用途核对

扫描了 `03_实验与结果/results/bench` 下 CSV、JSON、Markdown 和文本中的 BDD UUID 与 VisDrone 序列号，并单独核对 BDD 1,040 张训练、240 张开发、292 张历史留出、93 张 fresh、233 张 road-view、第 11 天 BDD58、UAVDT5、DroneVehicle-Night25、MIO 1,080、TrafficNight 274 和 523 张不同夜间原图。冻结序列与这些清单的序列号交集均为 0。

BDD 历史引用见 bdd_history_mentions.csv（bdd_history_mentions.csv），VisDrone 历史引用见 visdrone_history_mentions.csv（visdrone_history_mentions.csv），汇总见 bdd_history_summary.json（bdd_history_summary.json） 和 visdrone_audit_summary.json（visdrone_audit_summary.json）。

## 缺口

1. 航拍夜间负样本仍缺。VisDrone 的 4 个新序列全部是有车图，不能计算航拍无车误报率。已额外检查官方 test-dev 的 17 个序列；其中有夜间无车帧的 `uav0000073_04464_v`、`uav0000073_00600_v` 已在历史 `image_oblique_tracks_20261205` 中使用，不能作为新序列。
2. BDD、UAVDT、DroneVehicle-Night 的拍摄日期仍无法从现有标签核实；VisDrone 官方序列号可以确认，日期未知。
3. 现有结果只覆盖 12 个序列，不能代替更大规模跨序列结论。

## 复跑

在工程根目录执行。原始图像不在工程包内。`--data-root` 指向的数据目录需包含官方 `box_track_labels_trainval.zip`；两个准备脚本会下载选中的原图和 VisDrone 标注，评估脚本按同一目录读取 `bdd_selected` 与 `visdrone_selected`。

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_independent_sequences/prepare_bdd_selected.py --data-root E:/data/day13
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_independent_sequences/prepare_visdrone_selected.py --data-root E:/data/day13
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_independent_sequences/evaluate_frozen.py --data-root E:/data/day13
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_delivery/verify_day13.py --data-root E:/data/day13
```

`evaluate_frozen.py` 只读冻结清单，不写模型、不调阈值。最终自动核对见 ../day13_delivery/verification.json（../day13_delivery/verification.json）。
