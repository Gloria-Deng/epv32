# 第 5 天：正确车框、取景一致性与 12×12 信息损失

本日先用旧像素框精确复现历史 15/333、27/333、28/333 和夜间二选一 86/225，再用第 1 天正确 JSON 框重算同一批 333 辆车，最后只测试一个保持宽高比的新取景。数据、分数、分组和原图重建共 29 项核验通过。

## 结论

1. 历史数字全部复现，旧三种取景的 RGB、INT8、十分数和预测与归档逐项一致。
2. 旧 TrafficNight 像素框不正确，导致旧 `aerial_region` 的 28/333 和夜间 10/225 不能继续作为取景结论。正确框下 `aerial_region` 只有 20/333、夜间 2/225。
3. 正确框下最好的是 `pixel_training_1p24`：34/333，夜间 10/225。它已经保持车辆内部宽高比，并使用训练一致的 1.24 倍矩形和 3 px 上下文。
4. 新做的 `aspect_preserve_exact` 只保持宽高比、用边缘像素补边，不使用上下文，结果只有 10/333、夜间 1/225，不采用。
5. 12×12 下车辆短边通常只剩约 5 至 7 px，但分类错误与下采样误差、短边长度没有简单正相关。当前证据更支持取景语义和训练一致性，而不是单独的分辨率问题。
6. 第 6 天固定使用正确 JSON 框和 `pixel_training_1p24` 取景。

## 历史复现

| 取景 | 旧框正确数 | MIO | TrafficNight | 夜间二选一 |
|---|---:|---:|---:|---:|
| `exact_bbox` | 15/333 | 15/108 | 0/225 | 86/225 |
| `pixel_training_1p24` | 27/333 | 24/108 | 3/225 | 96/225 |
| `aerial_region` | 28/333 | 18/108 | 10/225 | 86/225 |

一律猜汽车在夜间为 133/225，仍高于三种取景的汽车/卡车二选一。旧框结果与归档 NPZ 的 RGB、INT8、十分数和预测全部相同，详见 summary.json（summary.json） 的 `archived_checks`。

## 正确 JSON 框重算

| 取景 | 正确数 | MIO | TrafficNight | 汽车 | 卡车 | 落入其余八类 | 夜间二选一 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exact_bbox` | 20/333 | 15/108 | 5/225 | 13/187 | 7/146 | 277 | 84/225 |
| `pixel_training_1p24` | 34/333 | 24/108 | 10/225 | 21/187 | 13/146 | 282 | 86/225 |
| `aerial_region` | 20/333 | 18/108 | 2/225 | 10/187 | 10/146 | 297 | 101/225 |
| `aspect_preserve_exact` | 10/333 | 9/108 | 1/225 | 8/187 | 2/146 | 301 | 85/225 |

MIO 没有坐标变化，所以三种旧取景在 MIO 上的 15、24、18 不变。夜间变化全部来自 TrafficNight 框坐标修正。

## 保持宽高比单因素实验

`aspect_preserve_exact` 与 `exact_bbox` 使用同一个正确框、同样 Lanczos、同样颜色顺序和量化，只把直接拉伸改为等比缩放到 32×32 内，再用边缘像素补边。

相对 `exact_bbox`：

- 两者都对 7 个，仅紧裁对 13 个，仅保持宽高比对 3 个，两者都错 310 个。
- 救回 3 个，全部是汽车：R055、R098、R118。
- 损失 13 个：4 个卡车 R013、R018、R045、R049；9 个汽车 R073、R089、R095、R108、R116、R146、R213、R214。
- 夜间救回 R118，丢失 R116、R146、R203、R213、R214。

该结果说明单独保持宽高比并不够。去掉上下文、引入补边后，结果比直接紧裁更差。

## 训练一致取景的收益

正确框下 `pixel_training_1p24` 相对 `exact_bbox`：

- 两者都对 6 个，仅紧裁对 14 个，仅训练一致取景对 28 个，两者都错 285 个。
- 净增 14 个正确，其中 MIO 净增 9 个，夜间净增 5 个。
- 救回 28 个：MIO 19 个，TrafficNight 9 个。
- 损失 14 个：MIO 10 个，TrafficNight 4 个。
- 夜间救回 R115、R121、R193、R197、R199、R201、R237、R254、R256；丢失 R116、R146、R213、R214。

完整 ID 和分类见 transitions.csv（transitions.csv） 与 predictions.csv（predictions.csv）。

## 原图、32×32 与 12×12

对每个目标记录车辆短边、32→12 面积缩放误差和量化误差。正确框下夜间 `pixel_training_1p24` 的平均值：

| 结果 | 目标数 | 车辆短边 32×32 | 车辆短边 12×12 | 32→12 平均像素差 | 量化平均像素差 |
|---|---:|---:|---:|---:|---:|
| 分类错误 | 215 | 16.58 px | 6.22 px | 9.76 | 0.314 |
| 分类正确 | 10 | 14.40 px | 5.40 px | 10.70 | 0.310 |

即使分类正确，车辆短边在 12×12 中也平均只有 5.40 px，细节损失明显。但错误组的下采样像素差反而更小，不能把错误归因于“下采样误差更大”。在 333 个目标上，正确与 12×12 短边的相关系数在 `pixel_training_1p24` 为 0.03，在 `exact_bbox` 为 -0.12；正确与下采样误差的相关系数为正，主要受暗夜图像误差更小、分类更难的混杂影响。

因此当前能确认的是：

- 12×12 保留了很少的车辆短边细节，5 至 7 px 很窄。
- 但分辨率指标不能解释大部分车型错误。
- 取景是否包含训练一致的上下文、是否保持训练内部比例，比单独保持宽高比更重要。
- 十分类仍大量落入其余八类，正确框下 `pixel_training_1p24` 也有 282/333 落入其他类。

## 代表车辆

每行依次显示原图红框、紧裁 32×32、保持宽高比 32×32、紧裁 12×12、保持宽高比 12×12。图中可见补边会改变车辆在输入中的占比，而 12×12 下轮胎、车窗和车头细节明显减少。

正确框下的原图、32×32 与 12×12 对照（review/corrected_contact_sheet.jpg）

## 第 6 天取景决定

第 6 天固定使用：

- 正确 JSON 原图框，不使用 `historical_*`，也不使用旧验证程序的归一化值。
- `pixel_training_1p24` 取景。
- 现有 12×12 INT8 输入和正式权重读取、整数导出流程。

选择依据是正确框下 34/333、夜间 10/225，为四种取景中最好的十类结果。该选择已写入 day6_framing.json（day6_framing.json），对应输入为 corrected_pixel_training_1p24_views.npz（corrected_pixel_training_1p24_views.npz）。

## 文件

| 文件 | 内容 |
|---|---|
| run_crop_study.py（run_crop_study.py） | 历史复现、正确框重算和宽高比实验 |
| predictions.csv（predictions.csv） | 2,664 行，两套坐标、四种取景、十类分数 |
| summary.json（summary.json） | 历史与正确坐标汇总、归档一致性 |
| transitions.csv（transitions.csv） | 取景之间救回与丢失目标 ID |
| crop_geometry.csv（crop_geometry.csv） | 每目标每坐标口径的实际裁剪几何 |
| resolution_metrics.csv（resolution_metrics.csv） | 车辆短边、下采样和量化误差 |
| resolution_summary.csv（resolution_summary.csv） | 分来源、车型正确与错误的统计 |
| night_resolution_summary.csv（night_resolution_summary.csv） | 夜间分辨率统计 |
| resolution_analysis.json（resolution_analysis.json） | 正确性与分辨率指标的相关性 |
| review_selection.csv（review_selection.csv） | 代表目标及面板 |
| day6_framing.json（day6_framing.json） | 第 6 天固定取景 |
| verification.json（verification.json） | 29 项核验，全部通过 |

## 复算命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/night_road_next10/day5_crop_aspect/run_crop_study.py
python -B 03_实验与结果/results/bench/night_road_next10/day5_crop_aspect/verify_results.py
python -B 03_实验与结果/results/bench/night_road_next10/day5_crop_aspect/analyze_resolution.py
python -B 03_实验与结果/results/bench/night_road_next10/day5_crop_aspect/make_review_sheets.py
```

本日只新增实验程序和结果，没有修改正式分类权重、固件或道路入口。
