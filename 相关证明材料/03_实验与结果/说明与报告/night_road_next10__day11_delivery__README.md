# 第 11 天研发汇总

本目录汇总检测、道路分类、正常入口、独立夜间组、8×4 调试和权重缓冲的决定。正式芯片与固件未改，夜间道路改版仍留在开发阶段。

## 决定

详见 DECISIONS.md（DECISIONS.md）。没有候选同时满足夜间收益、MIO 与八来源不退步、无车误触发不增和耗时条件。

## 证据入口

| 工作 | 结果目录 | 决定 |
|---|---|---|
| 明确卡车定义与同预算训练 | day11_vehicle_definitions（../day11_vehicle_definitions/README.md） | 采用数据定义，暂缓模型 |
| 独立夜间组与无车候选 | day11_independent_night（../day11_independent_night/README.md） | 58 张 BDD 候选已复现；49 张确认无车，18 张 DroneVehicle 航拍无车，5 张 UAVDT 航拍有车 |
| 正常入口计时 | day11_road_entry（../day11_road_entry/README.md） | 采用共用准备函数和完整计时 |
| 单框规则 | selection（../day11_road_entry/selection/summary.json） | 暂缓中心距离，淘汰第二次分类 |
| 真实检测框与扰动 | day11_detection_crop（../day11_detection_crop/README.md） | 不采用扰动候选 |
| 道路专用整数头 | day11_road_head（../day11_road_head/README.md） | 暂缓 road_small |
| 四组合整图比较 | combinations_road_head（../day11_road_entry/combinations_road_head/） | 33 张无车图误触发增加，不采用 |
| 8×4 首错 | day11_conv2_8x4_debug（../day11_conv2_8x4_debug/README.md） | 淘汰 |
| 36 项权重缓冲 | day11_conv2_weight_buffer（../day11_conv2_weight_buffer/README.md） | 暂缓 |

## 整图四组合

同一批请求交替执行正式定位、修正定位、正式十分类和 road_small。首次与重复请求都实际调用正常入口准备函数，再执行本机整数分类。

| 数据集 | 组合 | 主要结果 |
|---|---|---|
| 开发 152 张 / 182 目标 | 正式＋正式 | 夜间 0/74，MIO 10/108，首次 P95 140.11 ms |
| 开发 | 修正＋正式 | 夜间 0/74，MIO 14/108，首次 P95 137.41 ms |
| 开发 | 正式＋road_small | 夜间 2/74，MIO 21/108，首次 P95 139.46 ms |
| 开发 | 修正＋road_small | 夜间 2/74，MIO 34/108，首次 P95 132.13 ms |
| BDD 最终组 15 张确认无车 | 正式＋正式 | 选出车框 3，最终报车 1 |
| BDD 最终组 | 修正＋正式 | 选出车框 4，最终报车 2 |
| BDD 最终组 | 正式＋road_small | 选出车框 3，最终报车 13 |
| BDD 最终组 | 修正＋road_small | 选出车框 4，最终报车 13 |
| DroneVehicle 18 张确认无车 | 正式＋正式 | 选出车框 0，最终报车 15 |
| DroneVehicle | 修正＋正式 | 选出车框 0，最终报车 15 |
| DroneVehicle | 正式＋road_small | 选出车框 0，最终报车 10 |
| DroneVehicle | 修正＋road_small | 选出车框 0，最终报车 10 |
| UAVDT 5 张 / 50 框 | 正式＋正式 | 分对 1 |
| UAVDT | 修正＋正式 | 分对 2 |
| UAVDT | 正式＋road_small | 分对 2 |
| UAVDT | 修正＋road_small | 分对 2 |

BDD 是公开行车视角，49 张确认无车图按序列分为训练 17、开发 17、最终 15。DroneVehicle 是航拍无车视角，18 张全部最终评估。UAVDT 是航拍有车视角，5 张全部最终评估。三类分开报告，不混合成一个最终比例。33 张无车图上正式方案最终报车 16 张，修正定位配 road_small 报车 23 张，因此候选仍不采用。

开发集两套旧分类组合的 152 张选框和 1,520 个分数与各自归档逐项相同。road_small 的十分数列保存正式基类分数，最终预测单独保存，避免把修正后的投票误写成原十分类输出。

## 复算

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_road_entry/compare_combinations.py --dataset dev --road-head --out 03_实验与结果/results/bench/night_road_next10/day11_road_entry/combinations_road_head/dev
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_road_entry/compare_combinations.py --dataset bdd_final --road-head --out 03_实验与结果/results/bench/night_road_next10/day11_road_entry/combinations_road_head/bdd_final15
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_road_entry/compare_combinations.py --dataset dronevehicle --road-head --out 03_实验与结果/results/bench/night_road_next10/day11_road_entry/combinations_road_head/dronevehicle
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_road_entry/compare_combinations.py --dataset uavdt --road-head --out 03_实验与结果/results/bench/night_road_next10/day11_road_entry/combinations_road_head/uavdt
```

普通微调对照已保存在 combinations（../day11_road_entry/combinations/），不覆盖 road_small 结果。

## 正式状态与剩余工作

- 正式 RTL、AutoTile、常驻程序、四档固件、正式定位器和正式十分类均未改。
- 正常入口的主机代码已抽出共用模块，并新增显式 `--road-locator-model`/`-RoadLocatorModel` 开发参数；默认行为不变。
- 打包程序已把 `road_preparation.py` 加入成员清单，避免新包缺文件。
- 用户已确认首页更新。源库首页、工作区首页和打包程序固定文案已修正。第 11 天研发复核包的最终字节数、SHA-256、成员数和源文件一致性记录在包外回执 `02_正式提交/端侧神经网络加速芯片_高校赛道_第11天研发复核版_20261207.receipt.json`。四档各五个程序 20/20 逐字节一致，AutoTile 40/40 通过。
- 58 张 BDD 候选已复现，18 张航拍无车图已取得。5 张 BDD 和 2 张 DroneVehicle 待定图排除；拍摄日期和 DroneVehicle 官方序列名仍未知。
