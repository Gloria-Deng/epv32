# TrafficNight 夜间真卡车丢失诊断（2026-12-05）

## 结论

- 开发集为 MIO 108 张、TrafficNight 74 张。MIO 卡车旧二选一 35/54，新头 42/54；TrafficNight 卡车 21/30 → 14/30。
- TrafficNight 的逐图翻转要分清"分数流向"和"真实类别"：旧二选一判成卡车、新头改判汽车的行共 34 行，其中只有 **13 辆真卡车丢判**，另外 21 辆是旧头本就误判为卡车的汽车被新头纠正；旧判汽车、新判卡车的 7 行里 6 辆真卡车改对、1 辆汽车改错。按真实类别：真卡车 21/30 → 14/30（净 -7），真汽车 14/44 → 34/44（净 +20），两类合计 35 → 48。
- 夜间训练 138 张中，新头卡车 42/43，旧二选一 35/43；开发日期与训练日期完全隔离。训练高、开发下降，不能解释成单纯容量不足。
- 共享取图审计：TrafficNight marked 原图重绘与存档 32×32 不一致 0/212；同一 32×32 裁图走 `image_features` 与训练 INT8 不一致 0/212；修正后的 `--road-box` 入口与训练 marked 取景逐位一致 212/212（`roadbox_vs_training12` 不一致 0/212）。**共享取图代码未发现 RGB/缩放/填充/INT8 bug**。修正前的旧方形入口把框按方形边长归一并整数移动裁剪原点，212/212 与训练不一致（最大绝对 INT8 差 196），其中 34 个框触发整数 crop、34 个改变中心原点，全量 ID 见 `summary.json` 的 `legacy_square_entry_*`；本次已按第 1 天指示把 `aerial_region` 改回训练 marked 取景口径。整图普通入口与 marked 裁图的差异是预期取景差异，不当成 bug。逐图对比见 `pixel_path_comparison.csv`。
- MIO 原图普通/closeup 重绘与存档不一致 0/972、0/972。MIO 的 `road_box` 使用矩形 aerial framing，与 MIO closeup 的方形 1.35× + 26px context 不同，差异已注明为入口差异。

## 两种最值得修复的错误

### 1. 新线性头无护栏地推翻旧二选一

13 辆真卡车被新头丢判，它们在旧两类分数中全部本来就是卡车且全部仍判正确，旧 margin 中位数 21.0，新头 vote 中位数 -905.0。这不是旧头犹豫不决，而是新头在另一组特征方向上给出了更强反向证据。逐图例子：

| dev index | 日期 | frame | target | 旧 truck-car margin | 新头 vote | 32×32 亮度 | 框投影面积占比 | 框长宽比 |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 4 | 20231027 | 20231027222623 | designated | +21 | -2249 | 52.40 | 0.2770 | 1.80 |
| 6 | 20231027 | 20231027222647 | designated | +23 | -1361 | 58.77 | 0.2586 | 1.93 |
| 10 | 20231027 | 20231027222759 | designated | +25 | -1842 | 60.21 | 0.2481 | 2.01 |
| 12 | 20231027 | 20231027222823 | designated | +25 | -2305 | 62.82 | 0.2473 | 2.01 |
| 21 | 20231101 | 20231101205559 | designated | +1 | -2831 | 79.91 | 0.2932 | 1.70 |
| 27 | 20231101 | 20231101205810 | designated | +9 | -1208 | 64.15 | 0.3353 | 1.49 |
| 36 | 20231101 | 20231101210907 | primary | +23 | -26 | 144.22 | 0.4840 | 1.03 |
| 50 | 20231101 | 20231101211229 | designated | +2 | -905 | 85.92 | 0.4187 | 1.19 |
| 62 | 20231101 | 20231101211535 | designated | +16 | -257 | 52.08 | 0.3097 | 1.61 |
| 67 | 20231101 | 20231101211708 | designated | +24 | -459 | 53.74 | 0.3205 | 1.55 |
| 69 | 20231101 | 20231101211732 | designated | +18 | -833 | 62.47 | 0.3619 | 1.38 |
| 71 | 20231101 | 20231101211758 | designated | +14 | -42 | 64.27 | 0.3444 | 1.45 |
| 72 | 20231101 | 20231101211822 | primary | +24 | -818 | 59.32 | 0.3146 | 1.58 |

新头在夜间多认对的 20 辆汽车是真实收益的主要来源（MIO 汽车 +5、夜间汽车 +20，合计 +25 全部来自汽车）。建议下一轮固定卷积与数据，先比较"仅在新头与旧头一致时采用新头"或对高旧 margin 的真卡车保留旧判断。`guard_sensitivity.csv` 是开发集上的诊断灵敏度，不是已验证规则；阈值不能在开发集反复选择后当作独立收益。

### 2. 夜间裁图域偏移，而不是坐标或缩放代码错位

丢失组框投影面积占比中位数 0.31459497548752824，新头仍判对组 0.4345866358215521；丢失组亮度中位数 62.471555859375，仍判对组 73.68902421875。丢失组更偏向竖向窄框，在 1.24× 矩形取景 + context 合成后车辆占比更小，同时更暗。由于原图重绘、实际框入口、训练 INT8 三者的像素逐步相同，不能把这项归因于框偏、RGB 顺序、填充或 INT8 错位。

下一步应分别做“只改裁图比例/是否保留 context”和“只做照度增强”的配对实验；当前数据只能证明分布关联，不能证明低照度是主因。也不要直接宣称特征消失：丢失组与判对组的 128 维特征均值、非零比例及 L2 非零比例接近，见 `group_comparison.csv` 和 `night_truck_stats.csv`。

## 复算与数据版本

命令（在源码根执行）：

```powershell
python -B 02_验证与工具/tools/analyze_night_truck_loss.py `
  --data E:/codexproject/epv32_diverse_truck_sources_20261205 `
  --mio-archive G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar `
  --traffic-root E:/codexproject/epv32_night_vehicle_20261205/traffic `
  --views-root E:/codexproject/epv32_night_vehicle_20261205/views `
  --model 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected `
  --readout 03_实验与结果/results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz `
  --out 03_实验与结果/results/bench/image_night_truck_diagnosis_20261205
```

- 生成时间（UTC）：2026-12-05T14:59:59.017723+00:00。
- 分析脚本 SHA-256：`0f52a7b54db180808e345e4bfb8be5c81196ddfeeb8b98a0d10582da80f319d5`。
- 输入清单与 SHA-256：`input_hashes.csv`、`input_hashes.json`。split NPZ 的实际哈希同时与旧 `manifest.json` 对照：{'mio_train': True, 'mio_dev': True, 'traffic_train': True, 'traffic_dev': True}。
- 逐图预测：`dev_predictions.csv`（182 张）、`train_predictions.csv`（1,002 张）。
- 全部新旧头翻转逐图记录：`night_transitions.csv`（TrafficNight dev 卡车→汽车 34、汽车→卡车 7；MIO dev 卡车→汽车 15、汽车→卡车 17；训练集翻转也在同表）。
- 夜间全部训练/开发卡车统计：`night_truck_stats.csv`；分组比较：`group_comparison.csv`；按日期：`date_summary.csv`。
- 像素路径逐图：`pixel_path_comparison.csv`；证据图：`evidence/night_truck_contact_sheet.png` 与 `evidence/lost_*.png`。
- 汇总：`summary.json`、`summary.csv`。

## 口径与局限

- “车辆在框内占比”没有实例分割 mask，实际使用**标注矩形在 32×32 合成裁图中的投影面积比**，不是车身像素占比。
- MIO 文件名没有拍摄日期，日期记为 `unknown`；MIO 的普通取景与 TrafficNight 的 marked 取景本身不同，来源和取景效果不能分开归因。
- TrafficNight 每个框的 `track` 为空，无法做同一辆车的连续帧分析；开发仅两个日期、30 辆卡车，结论是开发集诊断，不是独立测试集结论。
- 亮度使用 BT.709 线性权重作用于 sRGB 像素均值，是相对照度代理，不是相机曝光或物理照度。
- 新头是开发阶段产物，未接入正式权重或固件。本脚本只读分析，不修改正式 10×10/12×12 模型、旧归档或固件。
