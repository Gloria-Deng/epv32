# 333 车辆定位、取景与十分类归因

正式复核将定位器的中央正方形坐标换回有相同中心和边长的原图像素区域。过去的逐日记录按原图宽高换算，历史表保留供比较。当前结论请使用 333 个目标（geometry_corrected/targets.csv）、2,269 个框（geometry_corrected/proposals.csv）、三个交叉表（geometry_corrected/summary.json）和16 个取景的分数（geometry_corrected/reorder_candidates.csv）。

按实际像素计算，22 个选中、其中 9 个分对。311 个未选中中，293 个无合适候选，12 个回整图，6 个选了另一框。只改选择次序最多再定位 3 个，它们的 16 个合格取景均未分对。在 293 个没有合适候选的目标中，182 个完整位于现有搜索区内，71 个部分位于区内，40 个在区外。训练时的人工标记取景为 28/333，自动取景按类别名称为 15/333，固定输入为 13/333。

使用 `python -B 03_实验与结果/results/bench/road333_attribution/recheck_reorder.py --out 03_实验与结果/results/bench/road333_attribution/geometry_corrected` 从候选原始数值和照片生成新表。两种坐标的区别与实板复核见独立工程验收（../next10_delivery_20261216/ACCEPTANCE.md）。以下是原始实验记录。

## 第 1 天：333 行索引

实际命令，在 01_项目源库_整合版 下执行：

```powershell
python -u -B 03_实验与结果/results/bench/road333_attribution/day1_align.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_attribution/logs/day1_align.txt
```

输出见 day1_summary.json（day1_summary.json），原始输出见 logs/day1_align.txt（logs/day1_align.txt）。脚本按 diverse_holdout_combined.npz 的 ids/labels 顺序对齐 mio_splits.csv、traffic_splits.csv 的 holdout 行、aerial_locator.csv 的 box_id 和实板 vehicle.csv 的 index。TrafficNight 使用 photos.csv 把归一化标注乘以原图宽高；MIO 从官方 gt_train.csv 按中心方形区域最大重叠找回原选中车辆，同时把该照片其它官方标注保存在 mio_all_annotations.json。

road333_index.csv（road333_index.csv） 保留来源、分组、日期、帧、照片、目标编号、NPZ 编号、原图路径或归档成员、原图尺寸、人工像素框、真实车型、原取景方式、历史定位状态和实板存档分数。原图尺寸计数为 720×480 共 93 车、342×228 共 15 车、2776×2208 共 225 车。

## 第 3 天：241 帧定位

实际命令：

```powershell
python -u -B 03_实验与结果/results/bench/road333_attribution/day3_locate.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_attribution/logs/day3_locate.txt
python -u -B 03_实验与结果/results/bench/road333_attribution/day3_export_rules.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_attribution/logs/day3_export_rules.txt
```

定位复用 ReferenceLocator.vehicle_boxes、centered_detection 和正式 yolox_nano.onnx。中心窗口为 0.76，vehicle_boxes 候选置信度为 0.10，aerial_detail 实际裁剪置信度为 0.20，选框公式和顺序未改。脚本用包装函数统计每帧实际前向次数，断言总计 241 次。

- day3_frames.csv（day3_frames.csv）：241 帧的候选数、正式选框、优先级、原图像素坐标、是否回整图和前向次数。
- day3_candidates.csv（day3_candidates.csv）：2,269 个候选的置信度、优先级、正式选框标志、归一化坐标和原图像素坐标。
- day3_all_annotations.csv（day3_all_annotations.csv）：本批 333 个目标和 MIO 其它官方标注与正式框的未取整 IoU。
- day3_old_rule_targets.csv（day3_old_rule_targets.csv）、day3_geometric_targets.csv（day3_geometric_targets.csv）：两种口径各一份 333 行逐目标结果。
- day3_targets.csv（day3_targets.csv）：合并明细，含 0.10 和 0.20 候选分别能达到的最高 IoU。
- day3_historical_differences.csv（day3_historical_differences.csv）：只有表头，表示重跑与历史 aerial_locator.csv 的候选数、选框和状态逐行无差异。
- day7_match_differences.csv（day7_match_differences.csv）：只有表头，表示旧规则与几何口径没有逐车差异。

旧规则状态互斥计数为：命中 20、所在帧无候选 169、有候选但低于 0.20 回整图 86、正式框未命中本车 58。按“是否存在 IoU>=0.50 的 0.10 候选”重新归因为：命中 20、无合适候选 290、有合适候选但正式入口回整图 15、有合适候选但选了另一框 8。0.20 以上候选可命中而正式框失手的目标为 6 个，涉及 6 帧；它们只说明改选框次序可能挽回，未把候选框直接当作已部署输出。

## 第 5 天：三组固定整数分类

实际命令：

```powershell
python -u -B 03_实验与结果/results/bench/road333_attribution/day5_classify.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_attribution/logs/day5_classify.txt
```

模型固定为 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected，输入 12×12，单遍十分类。整数路径为 load_model → forward_int8 得到 l2 → load_head(cifar_quadrants.npz) → scores_from_features；没有把 lg 基础 FC 当作正式车型分数。送入芯片的像素同时用 quantized_pixels(area_pixels(...)) 独立核算，断言与网络 a0 前 3 通道逐字节一致。

- archived_views.npz（archived_views.npz）：333 个存档输入，pixels 为 int8[N,12,12,3]，expected_scores 为 int16[N,10]。
- manual_views.npz（manual_views.npz）：333 个校正方向后人工框 aerial_region 输入，形状同上。
- auto_views.npz（auto_views.npz）：241 个正式自动 aerial_detail 输入，每帧只分类一次，同帧目标复用。
- day5_rgb_views.npz（day5_rgb_views.npz）：三组 32×32 RGB 输入，供人工复核。
- day5_views.csv（day5_views.csv）：每个目标三组共 999 行，含真实车型、十个整数分数、最高分类、正确标志、原图尺寸、人工像素框和 INT8 哈希。
- day5_auto_frames.csv（day5_auto_frames.csv）：241 帧自动分类结果及复用信息。

结果见 day5_summary.json（day5_summary.json），原始输出见 logs/day5_classify.txt（logs/day5_classify.txt）。存档视图为 13/333；人工框为 MIO 18/108、TrafficNight 10/225，合计 28/333；自动视图按车型名称为 MIO 13/108、TrafficNight 2/225，合计 15/333。自动视图 15 个车型猜对中，7 个未选中本车，8 个选中且认对。

## 第 7 天：归因表和逐目标答案

实际命令：

```powershell
python -u -B 03_实验与结果/results/bench/road333_attribution/day7_answers.py 2>&1 |
  Tee-Object -FilePath 03_实验与结果/results/bench/road333_attribution/logs/day7_answers.txt
```

该命令从第 1、3、5 天结果重新生成 road333_answers.csv 和三个交叉表，不依赖手工填数。

- road333_answers.csv（road333_answers.csv）：333 行最终答案，含定位 IoU、候选、正式框、回整图标志、两种匹配结果、三组预测和分数、人工复核位置及三个互斥归类字段。
- day7_table1_selection_auto.csv（day7_table1_selection_auto.csv）：未选中本车、选中但自动视图错、选中且自动视图对。
- day7_table2_selection_manual.csv（day7_table2_selection_manual.csv）：选中且人工框对、选中但人工框错、未选中但人工框对、未选中且人工框错。
- day7_table3_manual_vs_auto.csv（day7_table3_manual_vs_auto.csv）：两者都对、仅人工框对、仅自动视图对、两者都错。
- day7_tables.md（day7_tables.md）：上述三表的 MIO/夜间、汽车/卡车及来源×车型可读版本。
- day7_error_types.csv（day7_error_types.csv）：汽车卡车互判和落入其余八类的分开计数。存档为正确 13、汽车判卡车 1、卡车判汽车 3、落入其余八类 316；人工框为 28、5、13、287；自动视图按目标展开为 15、4、9、305。
- day7_frames.csv（day7_frames.csv）、day7_multi_target_frames.csv（day7_multi_target_frames.csv）：241 帧和 92 个多目标帧的单框限制、候选覆盖和重叠情况。

三个表均分别给出旧规则和几何口径；本批两种口径逐目标相同，所以数字相同。每行分组合计分别加回 333。92 个多目标帧意味着单框入口结构上最多覆盖 241/333，额外目标为 92；但当前没有一帧存在两个以上 IoU>=0.50 的合适候选，因此受单框限制而失去覆盖的合适候选目标实际为 0。同帧人工框 IoU>=0.50 的标注对也为 0，未发现本批目标间的框重叠歧义。

## 优先改进判断

1. 先处理搜索与候选生成：290/333 个目标连一个 IoU>=0.50 的 0.10 候选都没有，远大于选框问题。
2. 再处理低置信度回整图和选框：15 个目标有合适候选但回整图，8 个有合适候选但选了另一框；只改选框次序最多涉及 6 个目标，且这 6 个尚未做独立照片验证。
3. 人工框只有 28/333，说明即使定位到本车，12×12 取景与十分类仍是大面积错误来源，应另立取景和分类实验，不能把定位收益当作最终识别收益。
4. 每帧单框是入口结构上限，但不是本批当前合适候选丢失的主因。无车照片误报率没有本批标注，未作估计。

## 复算与板端衔接

从源码根依次运行第 1、3、5、7 天命令即可重建全部结果。只重算三个交叉表时，运行第 7 天命令即可。lead 可直接把 manual_views.npz 和 auto_views.npz 交给 03_实验与结果/results/bench/next10_delivery_20261216/run_exact_int8.py；archived_views.npz 用于复核已有 333 个存档实板结果。

## 第 9 天板端复核

lead 在同一 PYNQ-Z2、30.303 MHz、正式 12×12 固件上直接发送保存的 INT8：333 个人工框视图的 3,330 个分数和 333 个预测全部与电脑一致；241 个自动视图的 2,410 个分数和 241 个预测全部与电脑一致。两类输入首层均为 16,305 周期。摘要见 day9_manual_333_formal.json（../next10_delivery_20261216/day9_manual_333_formal.json） 和 day9_auto_241_formal.json（../next10_delivery_20261216/day9_auto_241_formal.json）。改用本轮采纳的 5×3 首层后，两类输入仍全部分数与预测一致，首层均为 13,124 周期，见 day9_manual_333_5x3.json（../next10_delivery_20261216/day9_manual_333_5x3.json） 和 day9_auto_241_5x3.json（../next10_delivery_20261216/day9_auto_241_5x3.json）。因此第 7 天三张表可由板端分数重算，数值不变。
