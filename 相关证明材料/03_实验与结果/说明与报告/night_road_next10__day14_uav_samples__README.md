# 第14天：同来源夜间航拍有车与无车样本

## 结论

本轮从 NAT2021-test 取得 5 个完整序列身份、12 张夜间航拍图：6 张有车图、6 张确认无车图，共 24 个人工复核车辆框。序列号与项目历史清单零交集。原图、来源视频和复核联系图保存在 `03_开发复现/航拍样本/`，本目录保存清单、标注、脚本和评估结果。

PYNQ-Z2 板端评估中，生产夜间档在 6 张无车图上没有有效框误报；普通航拍档在 3 张夜间桥梁路面图中有 1/3 张有效框误报，在 3 张园区步道图中为 0/3。两种配置的有车目标选中且分对均为 4/24。N01006 的两帧定位失败，是当前主要漏检来源。24 次板端推理的十分类分数与主机整数参考逐项一致。

## 来源与身份

- 作者项目页：https://vision4robotics.github.io/NAT2021/
- 官方仓库：https://github.com/vision4robotics/NAT2021
- 下载镜像：https://huggingface.co/datasets/flora67/AirScape-Dataset
- 固定镜像 revision：`a2faf5f4326baa2968a6e6992aa65166b1c59479`
- 镜像性质：AirScape 是二次镜像，不是官方新发布。镜像元数据标注 MIT；原始数据集许可未单独核实。
- 序列身份：镜像文件名保留官方 NAT2021-test 序列号。冻结序列为 `N01001`、`N01006`、`N01008`、`N04013`、`N05005`。
- 下载方式：按镜像 API 提供的文件大小和 LFS SHA-256 下载 5 个片段，逐片段核对 SHA-256 后解码原帧。完整候选下载清单和 66 个候选片段见 `03_开发复现/航拍样本/candidate_downloads.json`。
- UAVDark135：作者页可访问，但官方百度分享需要图形验证码。本轮未绕过，也未使用该来源。

视频描述只用于寻找候选。最终是否冻结由整帧原图和前后文决定，没有把单目标跟踪标注当作检测真值。

## 样本数量

| 用途 | 序列 | 图像 | 人工车辆框 |
|---|---|---:|---:|
| 有车 | N01001、N01006、N01008 | 6 | 24 |
| 确认无车 | N04013、N05005 | 6 | 0 |
| 合计 | 5 | 12 | 24 |

24 个框为 19 个汽车、5 个卡车/大型车辆。N05005 的 3 帧是夜间桥梁路面远景，整帧未见汽车、公交车或卡车；N04013 的 3 帧是夜间园区步道，可见人物和灯光，未见车辆。N05005 的 3 帧很暗，无车置信度为中等。道路和步道负样本在评估中分开统计。

逐图信息见 frames.csv（frames.csv），逐车框见 annotations.csv（annotations.csv），序列信息见 sequence_manifest.csv（sequence_manifest.csv），人工复核记录见 review_decisions.csv（review_decisions.csv），历史用途核对见 history_audit.json（history_audit.json）。

## 评估

评估直接调用正式道路入口使用的 `RoadPreparation` 和 `decide_road`，未训练、未调参。两种配置使用同一正式定位器：

| 配置 | 后端 | 有车选中且分对 | 有车图未定位 | 道路无车旧口径误报 | 道路无车有效框误报 | 步道无车有效框误报 |
|---|---|---:|---:|---:|---:|---:|
| 生产夜间档＋正式定位 | PYNQ-Z2 | 4/24 | 2/6 | 0/3 | 0/3 | 0/3 |
| 普通航拍档＋正式定位 | PYNQ-Z2 | 4/24 | 2/6 | 3/3 | 1/3 | 0/3 |

“旧口径”只判断十分类是否为 automobile 或 truck；“有效框”口径还要求正式定位找到满足置信度和尺寸条件的框。普通航拍档在 N05005 的第 0 秒帧找到有效框并分类为 automobile，形成 1/3 道路负样本误报；红框落在背景亮灯建筑，不在前景桥面，因此不能解释为“把路面当车”。另外两张桥梁图未定位。N04013 的 3 张步道图均未形成有效框误报。误报框原图见 evaluation_board/false_positive_nat2021_N05005_0000.jpg（evaluation_board/false_positive_nat2021_N05005_0000.jpg）。

逐图结果见 evaluation_board/per_image.csv（evaluation_board/per_image.csv），逐目标结果见 evaluation_board/per_target.csv（evaluation_board/per_target.csv），完整板端回执见 evaluation_board/raw_receipts.jsonl（evaluation_board/raw_receipts.jsonl），机器可读汇总见 summary.json（summary.json）。

板端使用正式 `RoadPreparation`、正式定位器和现有生产夜间档/普通航拍档位流，共 24 次单遍推理。每次板端十分类分数都与同一输入的主机整数参考逐项一致；本轮未构建位流、未修改芯片或固件。最终 `evaluation_method=pynq_z2`。

## 复跑

在工作区根目录执行：

```powershell
python -X utf8 -B 03_开发复现/航拍样本/download_candidates.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/build_manifest.py
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/evaluate.py --host-only --out 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/evaluation_host
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/verify.py --evaluation 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/evaluation_host
```

板卡空闲后执行正式入口评估，并重新生成汇总：

```powershell
./01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/run_evaluation.ps1
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/verify.py --evaluation 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/evaluation_board --require-board
```

干净包没有 `03_开发复现` 时，用 `-DataRoot` 指向只含冻结 JPG 的目录，或用 `-Workspace` 指向原始工作区。默认仍使用脚本所在工作区：

```powershell
./01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/run_evaluation.ps1 -DataRoot E:/data/day14/final_images
python -X utf8 -B 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/verify.py --evaluation 01_项目源库_整合版/results/bench/night_road_next10/day14_uav_samples/evaluation_board --require-board -DataRoot E:/data/day14/final_images
```

## 限制

1. 使用二次镜像，原始数据集许可未单独核实。
2. 3 张道路负样本是夜间桥梁路面远景，3 张非道路负样本是园区步道；桥梁图很暗，置信度中等。
3. 人工框只覆盖整帧中可辨识车辆，未把不可分辨光点强标为车辆。
4. 有车目标覆盖仅 4/24，N01006 两帧定位失败，不能据此宣称模型已解决夜间航拍漏检。
5. 样本只有 5 个序列、12 帧，道路负样本只有 3 帧且很暗；不能据此估计稳定的跨序列误报率。
