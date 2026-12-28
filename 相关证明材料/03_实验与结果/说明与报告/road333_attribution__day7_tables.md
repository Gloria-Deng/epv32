# 第 7 天交叉表

以下是送验版按整图宽高换算的历史结果。正式验收采用[按原图像素重算的结果](geometry_corrected/summary.json)。

## 表一　选中本车与否 × 自动视图十分类

| 分组 | not_selected | selected_auto_wrong | selected_auto_correct | 合计 |
|---|---:|---:|---:|---:|
| all | 313 | 12 | 8 | 333 |
| mio | 93 | 8 | 7 | 108 |
| traffic | 220 | 4 | 1 | 225 |
| automobile | 171 | 10 | 6 | 187 |
| truck | 142 | 2 | 2 | 146 |
| mio_automobile | 43 | 6 | 5 | 54 |
| mio_truck | 50 | 2 | 2 | 54 |
| traffic_automobile | 128 | 4 | 1 | 133 |
| traffic_truck | 92 | 0 | 0 | 92 |

## 表二　选中本车与否 × 人工框十分类

| 分组 | selected_manual_correct | selected_manual_wrong | not_selected_manual_correct | not_selected_manual_wrong | 合计 |
|---|---:|---:|---:|---:|---:|
| all | 5 | 15 | 23 | 290 | 333 |
| mio | 4 | 11 | 14 | 79 | 108 |
| traffic | 1 | 4 | 9 | 211 | 225 |
| automobile | 4 | 12 | 9 | 162 | 187 |
| truck | 1 | 3 | 14 | 128 | 146 |
| mio_automobile | 3 | 8 | 7 | 36 | 54 |
| mio_truck | 1 | 3 | 7 | 43 | 54 |
| traffic_automobile | 1 | 4 | 2 | 126 | 133 |
| traffic_truck | 0 | 0 | 7 | 85 | 92 |

## 表三　人工框与自动视图十分类

| 分组 | both_correct | manual_only | auto_only | both_wrong | 合计 |
|---|---:|---:|---:|---:|---:|
| all | 8 | 20 | 7 | 298 | 333 |
| mio | 6 | 12 | 7 | 83 | 108 |
| traffic | 2 | 8 | 0 | 215 | 225 |
| automobile | 5 | 8 | 5 | 169 | 187 |
| truck | 3 | 12 | 2 | 129 | 146 |
| mio_automobile | 4 | 6 | 5 | 39 | 54 |
| mio_truck | 2 | 6 | 2 | 44 | 54 |
| traffic_automobile | 1 | 2 | 0 | 130 | 133 |
| traffic_truck | 1 | 6 | 0 | 85 | 92 |

## 匹配口径差异

旧规则与几何口径选中结果不同的目标：0。逐车说明见 day7_match_differences.csv。

## 未选中原因与单框限制

- 无合适候选：290。
- 有候选但正式入口回整图：15。
- 有候选但选了另一框：8。
- 仅改选框次序可能有 0.20 以上合适候选的目标：6，涉及 6 帧。
- 已选中一辆后，受每帧单框输出限制而未覆盖的合适候选目标：0，涉及 0 帧。
- 多目标帧：92；正式框同时与多个本批目标 IoU>=0.50 的帧：0。
- 333 个目标分布在 241 帧，单框入口结构上最多覆盖 241 个，额外目标为 92 个；这不等于可挽回数。
- 同帧人工框互相 IoU>=0.50 的标注对：0，涉及 0 帧。
