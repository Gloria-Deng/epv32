# 道路与芯片研发记录

本目录保存第 1 至第 14 天的数据、训练、评估和失败候选。第 14 天采纳只读第二层权重缓冲，正式检测器与十分类保持不变，采用决定见 day14_delivery/DECISIONS.md（day14_delivery/DECISIONS.md）。

| 天 | 内容 | 报告 |
|---|---|---|
| 1 | 数据分组、历史目标、重复图片和坐标复核 | day1_data_split（day1_data_split/README.md） |
| 2 | 夜间逐目标损失阶段 | day2_loss_analysis（day2_loss_analysis/README.md） |
| 3 | 定位器亮度单因素对照 | day3_brightness（day3_brightness/README.md） |
| 4 | 416 YOLOX 夜间整图微调 | day4_yolox_finetune（day4_yolox_finetune/README.md） |
| 5 | 正确车框、取景一致性与 12×12 信息损失 | day5_crop_aspect（day5_crop_aspect/README.md） |
| 6 | 12×12 INT8 十类候选 | day6_int8_candidate（day6_int8_candidate/README.md） |
| 7 | 旧／新定位与旧／新分类交叉验证 | day7_combinations（day7_combinations/README.md） |
| 8 | 20 VRF 第二层 8×4 复用候选 | day8_conv2_input_reuse（day8_conv2_input_reuse/README.md） |
| 9 | 正式方案最终评估记录 | day9_final_evaluation（day9_final_evaluation/README.md） |
| 10 | 独立解压、重建与正常入口复核 | day10_delivery（day10_delivery/README.md） |
| 11 | 独立夜间组、道路四组合与 36 项缓冲原型 | day11_delivery 决定（day11_delivery/DECISIONS.md） |
| 12 | 道路输出、独立数据排查、权重分布式 RAM 与第 20 条指令 | day12_delivery（day12_delivery/README.md） |
| 13 | 独立夜间序列、道路复算与权重缓冲候选板端验证 | day13_delivery（day13_delivery/DECISIONS.md） |
| 14 | 常驻权重缓冲、统一道路评分与 NAT2021 航拍正负样本 | day14_delivery（day14_delivery/DECISIONS.md） |

## 关键结论

- TrafficNight 旧像素框坐标有误；正确 JSON 框下，训练一致的 `pixel_training_1p24` 取景为 34/333、夜间 10/225。
- 新检测与新分类能提高开发集夜间分对，但保留来源退步，且没有已确认无车图，均不采用。
- 8×4 卷积候选在 20 VRF 内溢出，周期大幅增加且分数变化，不采用。
- 正式道路入口继续使用旧 YOLOX-Nano、旧 `vehicle_selected` 和 0.76 搜索区；正式芯片继续使用 20 VRF、5×3 首层和 4×4 bias 复用第二层，并增加范围明确的只读权重缓冲。
