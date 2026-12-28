# 第 11 天任务 2：独立夜间组与无车候选

## 结论

- 已取得 Kaggle 公开镜像中的 BDD100K Detection 2020 `det_val.json`，精确复现审计中的 58 张夜间道路无车辆检测标注候选。旧版 53 张全部是这 58 张的子集，新增 5 张。
- 58 张逐图复核结果为 49 张确认无车、5 张待定、3 张明确有车、1 张非夜景。49 张确认无车图按完整序列分为训练 17、开发 17、最终评估 15。
- 新增 UAVDT 夜间航拍 5 张、4 个官方序列、50 个官方车辆框，全部留作最终评估。
- 新增 DroneVehicle-Night 空标注候选 25 张，逐张查看 RGB 原图，暗图同时查看配对红外。结果 18 张确认无车、5 张明确有车、2 张待定。18 张确认无车图全部留作最终评估。
- 当前最终评估共 38 张：BDD 15 张无车、UAVDT 5 张有车、DroneVehicle-Night 18 张无车。公开行车视角与航拍视角分开报告。

## 分组数量

| 组 | 来源 | 视角 | 序列 | 照片 | 有车 | 确认无车 | 待定 | 汽车 | 卡车 | 其他车辆 | 用途 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BDD 确认 | BDD100K Detection 2020 | 行车 | 16 | 17 | 0 | 17 | 0 | 0 | 0 | 0 | 训练 |
| BDD 确认 | BDD100K Detection 2020 | 行车 | 17 | 17 | 0 | 17 | 0 | 0 | 0 | 0 | 开发 |
| BDD 确认 | BDD100K Detection 2020 | 行车 | 15 | 15 | 0 | 15 | 0 | 0 | 0 | 0 | 最终评估 |
| BDD 待定 | BDD100K Detection 2020 | 行车 | 5 | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 排除 |
| BDD 有车 | BDD100K Detection 2020 | 行车 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 排除 |
| BDD 非夜景 | BDD100K Detection 2020 | 行车 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 排除 |
| UAVDT 未用夜图 | UAVDT benchmark M test | 航拍，bird/side/front | 4 | 5 | 5 | 0 | 0 | 46 | 1 | 3 | 最终评估 |
| DroneVehicle 确认无车 | DroneVehicle-Night V2 | 航拍 | 18 | 18 | 0 | 18 | 0 | 0 | 0 | 0 | 最终评估 |
| DroneVehicle 有车 | DroneVehicle-Night V2 | 航拍 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 排除 |
| DroneVehicle 待定 | DroneVehicle-Night V2 | 航拍 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 排除 |

逐序列照片、日期、相机、数量和用途见 sequence_manifest.csv（sequence_manifest.csv），机器可读汇总见 night_groups.csv（night_groups.csv）。同一序列不拆分到不同用途。

## BDD100K 58 张候选

Detection 2020 标签文件为 65,897,652 B，SHA-256 `1a1b42ff519fce67b03daf41c0122c81bc31452e333b7ccb956a0a5fd72ac04c`，含 10,000 帧。按夜间、城市道路/高速/住宅区、无 `car/truck/bus/train/motor/bike` 检测标签筛选，正好得到 58 张。来源、准确站内路径和差集见 detection2020_retry（detection2020_retry/README.md）。

- 49 张确认无车。19 张过暗图另用 gamma 0.32、自动对比度和 1.15 倍对比度增强复核；原图字节和哈希不变。
- 5 张待定：`b4b99a3e-21dfc344.jpg`、`b51daa04-f4e62d2f.jpg`、`b9d42546-22bbbe03.jpg`、`c55fef10-97ed70d9.jpg`、`c5b7b466-eac86195.jpg`。远处灯光无法确认是否为车辆，不计入无车统计。
- 3 张明确有车：`b4ef573f-a98f72d3.jpg`、`c1d49e85-c8f5e1a5.jpg`、`c3ac34e8-2701e034.jpg`。人工框保存在合并标注中。
- 1 张排除：`b5a4b486-35c3edb4.jpg` 实际为白天或黄昏，与夜间元数据不符。

58 张原图位于 `E:/codexproject/night_independent_20261207/bdd_images/`。

## UAVDT 航拍最终组

| 序列 | 照片 | 相机 | 车辆框 |
|---|---|---|---:|
| M0203 | M0203_000001.jpg | bird | 3 |
| M0205 | M0205_000362.jpg、M0205_000453.jpg | side | 16 |
| M1001 | M1001_000001.jpg | front | 13 |
| M1101 | M1101_000001.jpg | side | 18 |

标签读取官方 `GT/*_gt_whole.txt`，保留对象编号、出界和遮挡字段。汽车映射十类 1，卡车映射 9，公交车保留其他车辆。5 张没有用于训练、阈值选择或模型比较。上表由 summarize_uavdt_counts.py（summarize_uavdt_counts.py） 从逐车标注重新计数，修正了原说明中的 8、17、13、12；生成表见 uavdt_counts_table.md（uavdt_counts_table.md），逐车记录见 uavdt_annotations.csv（uavdt_annotations.csv）。

## DroneVehicle-Night 航拍无车组

ScienceDB V2 数据包中全部 17,238 个 RGB 标签已扫描，空标注 25 张。25 张均查看 RGB 原图，暗图同时查看配对红外，结果 18 张确认无车、5 张明确有车、2 张待定。18 张确认无车图只用于最终评估，不用于训练或调参。

原始序列名、拍摄日期和相机型号没有发布，EXIF 为空。当前用相邻帧视觉连续性建立临时序列号，不把它称为官方序列。完整记录见 dronevehicle_night（dronevehicle_night/README.md）。

## 评分程序读取

- images.csv（images.csv）：58 张 BDD 候选的来源、日期、相机、序列、复核状态、原因和用途。
- uavdt_images.csv（uavdt_images.csv）：5 张 UAVDT 原图及官方车辆数量。
- dronevehicle_images.csv（dronevehicle_images.csv）：25 张 DroneVehicle 候选的规范化清单，其中 18 张进入最终评估。
- annotations.csv（annotations.csv）：BDD 3 个人工车辆框和 UAVDT 50 个官方车辆框，共 53 个。字段 `final_class_id` 中汽车为 1、卡车为 9，公交车为空；坐标是原图像素。
- final_labels.csv（final_labels.csv）：38 张最终评估照片的图像级标签。`no_vehicle` 仅用于视觉确认无车图，`vehicle` 仅用于官方完整车辆标注的 UAVDT 图。待定和非夜景图不在文件中。
- night_groups.csv（night_groups.csv）、sequence_manifest.csv（sequence_manifest.csv）：组与序列的数量、用途和照片清单。

BDD 训练/开发/最终评估划分只按确认无车序列排序后轮转，尚未用于任何模型训练。若后续调整用途，必须整序列移动，并重跑汇总和验证。

## 数据隔离与缺口

- BDD 的 `c1924b4e` 两张均为确认无车且同属一个用途，`c7640ee1` 两张同为确认无车且同属一个用途。UAVDT 的 M0205 两帧都属于最终评估。DroneVehicle 每个临时序列只使用一张候选图，相邻上下文帧不进入评估。
- 三组照片均与第 1 天 `frames.csv` 无同名重叠，并核对当前源库 CSV 无引用。
- BDD 提供公开行车视角的无车误触发统计；DroneVehicle-Night 提供新的航拍无车统计。两者不混成一个比例。
- 5 张 BDD 和 2 张 DroneVehicle 待定图继续排除，不影响已确认组的统计。
- BDD、UAVDT 和 DroneVehicle 的拍摄日期均无法从现有标签核实，不能声称日期独立。DroneVehicle 官方序列名也未发布。

## 下载来源

完整 URL、取得内容和核实状态见 sources.csv（sources.csv）。BDD Detection 2020 标签来自 Kaggle 公开镜像，图片来自 Berkeley 和同一 Kaggle 数据集；UAVDT 使用官方属性与 GT；DroneVehicle-Night 使用作者 ScienceDB V2 发布包。

## 复算

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/detection2020_retry/reproduce_candidates.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/build_bdd58_from_cache.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/apply_bdd58_review.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/prepare_uavdt_independent.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/prepare_dronevehicle_manifest.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/summarize_groups.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/verify_independent.py
```

图片和下载件放 `E:/codexproject/night_independent_20261207`，源库只保存清单、标签、复核记录和复跑程序。检查结果见 verification.json（verification.json）。

## 待确认事项

- 5 张 BDD 和 2 张 DroneVehicle 待定图仍不能确认车辆有无，当前排除。
- 三组拍摄日期均未知，DroneVehicle 官方序列名也未发布。
- DroneVehicle 的 18 张无车图是独立帧，不构成完整无车视频序列；最终报告按临时序列逐组列出。
