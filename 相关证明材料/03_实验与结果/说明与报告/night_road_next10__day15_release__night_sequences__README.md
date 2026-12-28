# 第15天夜间航拍候选序列

## 当前结论

第一轮得到 9 个官方序列、20 帧：5 个有车序列、4 个无车序列。无车序列中只有 N04042 是道路负样本，N04014、N04043、N05007 是步道或广场负样本。第一批“5 个道路负序列”目标目前只完成 1/5，缺口 4 个；没有用有车图或步道图充数。

全部样本状态为 candidate。第一人复核人为 night-sequences，第二人复核为空，未标记 frozen independent。开发集与独立评估候选集按官方序列号划分，双方零交集，与 day14 冻结的 N01001、N01006、N01008、N04013、N05005 也零交集。

## 序列与帧

| 用途 | 开发集 | 独立评估候选集 |
|---|---|---|
| 有车 | N02044、N08003 | N08019、N09001、N02054 |
| 道路无车 | N04042 | 无 |
| 非道路无车 | N04014 | N04043、N05007 |

每个有车序列 2 帧，共 10 帧；N04042、N04014 各 3 帧，N05007、N04043 各 2 帧，共 10 帧。同序列多帧只计一个场景。

人工登记 50 个车辆框：47 个汽车、1 个公交车、2 个卡车。30 个框标为 uncertain，主要来自 N08003 的暗光桥面、N09001 第 2 秒帧和 N02054 第 3 秒帧。第二人应优先复核这些框；未确认前不得把 uncertain 框当冻结真值。

逐帧信息见 frames_candidate.csv（frames_candidate.csv），逐车框见 annotations_candidate.csv（annotations_candidate.csv），序列汇总见 sequence_summary.csv（sequence_summary.csv），机器可读汇总见 summary.json（summary.json）。

## 复核过程

先看 1280×720 无框原图和前后文，再运行现有 RoadPreparation。定位器输出只作线索，没有直接写入标注。人工决定存放在 manual_annotations.json（manual_annotations.json），构建脚本据此生成 annotations_candidate.csv（annotations_candidate.csv）。

- 无框总联系图：all_selected_no_boxes.jpg（review_no_boxes/all_selected_no_boxes.jpg）
- 逐序列无框前后文：`review_no_boxes/`
- 定位器候选总联系图：all_candidates.jpg（review_with_candidates/all_candidates.jpg）
- 人工候选框总联系图：all_manual_candidates.jpg（review_with_manual/all_manual_candidates.jpg）
- 逐帧人工框：`review_with_manual/`
- 定位器原始候选：`locator_candidates.csv`、`locator_receipts.json`

小联系图会漏看车辆。N02022、N08011、N02026、N03008、N02020、N04010、N04037 最初进入候选，查看原帧后确认有车，已从无车选择中剔除。N08019 原帧有车，只保留为有车序列。N09006 片段3的0秒和2秒原图也可见车辆，不能作为桥梁负样本。剔除记录见 rejected_candidates.csv（rejected_candidates.csv），部分原帧和搜索联系图保留在 `review_search/`、`review_no_boxes/`。

## 来源与授权

- 作者项目页：https://vision4robotics.github.io/NAT2021/
- 官方仓库：https://github.com/vision4robotics/NAT2021
- 下载镜像：https://huggingface.co/datasets/flora67/AirScape-Dataset
- 固定镜像 revision：`a2faf5f4326baa2968a6e6992aa65166b1c59479`
- 镜像性质：AirScape 是二次镜像，不是官方新发布。镜像元数据标注 MIT；NAT2021 原始数据许可未单独核实。本目录不宣称已取得原始作者单独授权。
- 每个序列的来源 URL、片段 SHA-256、镜像 revision 和授权说明见 `frames_candidate.csv`、`sequence_summary.csv`、`source_receipts.json` 与 `additional_download_receipts.json`。

## 复跑

在工作区根目录执行：

```powershell
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences/download_additional.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences/prepare_candidates.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences/propose_boxes.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences/build_outputs.py
```

`prepare_candidates.py` 会核对片段大小和 SHA-256，按 `selection.json` 抽取原帧并生成无框联系图。`propose_boxes.py` 调用正式定位器。`build_outputs.py` 只把 `manual_annotations.json` 中的人工决定写为标注。

## 待确认事项

1. 道路负序列只有 1 个，尚未达到 5 个；需要继续从 NAT2021 其他片段寻找真实空路窗口。
2. 30 个车辆框为 uncertain，尤其 N08003 两帧的桥面框，需第二人逐框确认或删除。
3. 样本没有可核实的飞行高度元数据，只能记录俯视/斜视等画面特征，不能宣称高度严格配对。
4. 亮度和场景只做了定性配对与平均亮度记录，未做辐射度校准。
5. 第二人复核完成前，独立评估候选集不得改称 frozen independent。
