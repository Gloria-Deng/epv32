# 第 12 天任务 3：独立夜间道路数据排查

## 结论

1. 没有取得可确认的全新拍摄序列。BDD100K 的 UUID 前缀只是文件名分组，不是已核实的官方视频、行程或拍摄批次编号。本次 36 张候选只能称为“历史清单未引用图像”，不能称为独立新序列。
2. 36 张 BDD100K train 夜间道路候选已逐图处理：24 张官方空车辆标注候选中，23 张确认无车、1 张待定；另有 12 张官方有车图，含 60 个汽车框、87 个卡车框，共 147 个车辆框。
3. 35 张已确认无车或官方有车图进入冻结评估清单。它们与 BDD100K 1,040 张训练、240 张开发、93 张 fresh、233 张 road-view 和第 11 天 58 张候选的照片名及 UUID 前缀交集均为 0。该结果只证明历史清单未引用，不证明拍摄序列独立。
4. 原有 38 张回看组保持不变：BDD15 无车、UAVDT5 有车、DroneVehicle-Night18 无车。没有把新候选并入该组，也没有用于拟合、阈值选择或模型比较。
5. 航拍方向没有取得新的已确认无车序列。UAVDT 的 5 个官方夜间组全部已用；DroneVehicle-Night 的 25 个官方空标注已全部复核；VisDrone 和伊拉克归档没有找到可确认的新本地夜间序列。

## 数量

| 项目 | 数量 | 口径 |
|---|---:|---|
| 确认的全新拍摄序列 | 0 | 没有官方视频/行程/批次映射 |
| 确认的全新独立组 | 0 | 不把文件名前缀当序列 |
| 历史清单未引用候选 | 36 | 24 无车标注候选 + 12 官方有车 |
| 确认无车图像 | 23 | 原图和增强图均未见车辆；序列独立性未核实 |
| 待定图像 | 1 | `00cea101-293a30b5.jpg`，远处灯光不能排除车辆 |
| 官方有车图像 | 12 | 60 汽车框、87 卡车框、0 其他车辆框 |
| 冻结评估清单 | 35 | 23 无车 + 12 有车；仍为候选诊断组 |
| 原有回看组 | 38 | BDD15 + UAVDT5 + DroneVehicle-Night18 |

BDD100K 旧版逐图标签中，夜间且道路场景共有 39,437 张，其中无 `car/truck/bus/train/motor/bike` 标注 477 张：train 316、val 53、test 108。train 中按 UUID 前缀排除历史引用后有 304 张，本次按场景均衡抽取 24 张做视觉复核。val 的 53 张已全部属于第 11 天 58 张候选集合，没有剩余 val 无车候选。

## 历史用途交叉核对

扫描了 `03_实验与结果/results/bench` 下全部 CSV、JSON、Markdown 和文本中的 BDD UUID 与 UAVDT `M####` 引用，并单独核对以下清单：

- 第 1 天 MIO 1,080 张和 TrafficNight 274 张的 training/development/historical_reference 用途。
- `road333` 241 张、333 目标和 `independent182` 152 张、182 目标。
- BDD100K 1,040 张训练、240 张开发、292 张历史留出、93 张 fresh、233 张 road-view。
- 第 11 天 BDD58、UAVDT5、DroneVehicle-Night25 候选及最终38张。
- `image_night_acceleration_20261205` 的 523 张不同原图、624 个逐框结果：TrafficNight225、UAVDT93、Iraq51、VisDrone daytime39、DroneVehicle RGB216。
- 同目录 54 张原图、108 次 CPU/DirectML 往返计时。

逐项数量见 history_usage.csv（history_usage.csv），BDD 显式交集见 bdd_history_overlap.csv（bdd_history_overlap.csv），汇总见 audit_summary.json（audit_summary.json）。

## 来源排查

完整表见 source_audit.csv（source_audit.csv）。要点如下：

| 来源 | 本地情况 | 夜间证据 | 本次结论 |
|---|---|---|---|
| MIO-TCD | 官方 tar 在 G 盘，1,080 张已用 | 无时段字段，EXIF 为空 | 108,920 张未选图不能确认夜间或序列 |
| TrafficNight | 274 张及完整 JSON 在 E 盘 | 夜间数据集，文件名有日期时间 | 7 个日期全部已用，无新序列 |
| BDD100K | 1,665 张本地图全部已用；公开 ZIP 可读 | 官方 `timeofday=night` | 36 张历史未引用图；官方视频/drive 身份未核实 |
| UAVDT | 属性、GT 本地，302 帧缓存 | 官方夜间属性 | 5 个夜间组全部已用，无新组 |
| DroneVehicle-Night | V2 全量 RGB 标签已扫描 | 专用夜间数据集 | 25 个空标注已全部复核，无新空标注 |
| VisDrone | DET 归档本地 | DET 无时段；MOT 有夜间上下文 | 未用 DET 图不能确认夜间，MOT 序列已用 |
| Iraq UAV | G 盘 2,160 张 VOC | 无官方时段 | 暗光多帧组均已用，单车图无法确认批次 |
| A2D2 / FishEye8K / KITTI | 本地缓存已审计 | 无新夜间组或元数据不足 | 不新增 |

公开来源及访问结果记录在 source_audit.csv（source_audit.csv）。BDD 图像来自 Berkeley 100K 图像归档（http://128.32.162.150/bdd100k/bdd100k_images_100k.zip），标签来自本机 `E:/codexproject/night_independent_20261207/bdd100k_labels.zip`。只下载到内存并生成小型复核图，没有把原图复制进工程目录。

## 缺口

1. 车载视角：BDD 图像的官方视频、drive 或行程映射尚未取得，因此 23 张确认无车图和 12 张有车图仍不能组成已确认独立拍摄序列。
2. 航拍视角：没有新的官方夜间序列，也没有新的明确空标注无车序列。UAVDT 不能用“GT 中没有行”代替空标注；DroneVehicle-Night 没有剩余空标注候选。
3. 卡车：BDD 候选已有 87 个官方卡车框，但同样受序列独立性未核实限制。航拍新卡车序列未取得。
4. 日期：BDD、UAVDT、DroneVehicle-Night 的拍摄日期仍无法从现有标签核实。

## 评估入口

evaluate_new_groups.py（evaluate_new_groups.py） 读取 evaluation_manifest.csv（evaluation_manifest.csv） 和 annotations.csv（annotations.csv），复用主工程 `RoadPreparation`、正式 `vehicle_selected` 分类器和 `02_验证与工具/tools/road_decision.py`。它同时记录：

- `legacy_reported_vehicle`：十类预测为汽车或卡车，不考虑是否定位到有效框。
- `reported_vehicle`：`decide_road()` 判定已定位且车型为汽车或卡车。
- `road_status` 与 `road_located`：未定位、车型未确认、汽车、卡车及是否定位。
- 有车图的选中标注、IoU、是否选中且分对，以及十个整数分数和电脑端各阶段用时。

默认只验证清单，不运行模型。参数已经锁定后，显式加 `--run` 才做诊断评估：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/evaluate_new_groups.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/evaluate_new_groups.py --run
```

结果写到本目录 `evaluation/`。原图优先读取 `local_image_path`；没有本地路径时按清单中的 ZIP 成员和 HTTP Range 信息直接读取公开归档，不落原图。当前 35 张清单的 ZIP 定位字段已补齐，默认验证 9 项全部通过。若清单缺少 ZIP 定位字段，程序会读取归档中央目录，速度较慢。

诊断运行状态：35 张已全部完成。首次运行在 `image_reference()` 返回值解包处中止，未产生成绩；修正为 `_, reference = image_reference(...)` 后重新运行，35 张原图范围读取、定位、分类和道路决定均完成。结果见 evaluation/summary.csv（evaluation/summary.csv） 和 evaluation/per_image_results.csv（evaluation/per_image_results.csv）。

| 诊断组 | 图像 | 定位到有效框 | 旧口径报车 | 新口径报车 | 未定位 | 车型未确认 | 选中且分对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 确认无车 | 23 | 4 | 2 | 0 | 19 | 4 | 不适用 |
| 官方有车 | 12 | 11 | 4 | 4 | 1 | 7 | 0 |

有车组的 4 张报车没有对应到正确标注目标，因此“选中且分对”为 0。该诊断说明正式模型在这批图像上仍不能稳定定位和分类，也再次说明图像未引用不能代替序列独立。

复算清单和复核图：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/prepare_independent.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/finalize_review.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/build_audit.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_independent_sequences/evaluate_new_groups.py
```

## 文件

- source_audit.csv（source_audit.csv）：完整来源、本地数据、夜间证据、历史用途和缺口。
- history_usage.csv（history_usage.csv）：训练、开发、历史评估和板端逐图结果的数量及出处。
- bdd_history_overlap.csv（bdd_history_overlap.csv）：36 张候选与四组 BDD 历史清单的精确交集。
- candidate_manifest.csv（candidate_manifest.csv）：36 张候选及官方标签、来源、历史关系和冻结标记。
- review_decisions.csv（review_decisions.csv）：24 张无车候选的逐图视觉决定。
- reviewed_images.csv（reviewed_images.csv）：36 张复核后的完整状态。
- evaluation_manifest.csv（evaluation_manifest.csv）：35 张冻结诊断图，含 23 张确认无车和 12 张官方有车。
- annotations.csv（annotations.csv）：12 张有车图的 147 个官方车辆框。
- group_summary.csv（group_summary.csv）：按场景和状态统计图像与车辆对象。
- final_summary.json（final_summary.json）：机器可读最终数量。
- review_bdd_no_vehicle_candidates.jpg（review_bdd_no_vehicle_candidates.jpg）：24 张无车候选原图与增强图。
- review_bdd_vehicle_candidates.jpg（review_bdd_vehicle_candidates.jpg）：12 张官方有车候选。

所有候选的 `fitting_allowed` 均为 0。任何后续训练、阈值选择或模型比较都不能使用本目录图像，除非先补齐官方序列身份并重新划分用途。
