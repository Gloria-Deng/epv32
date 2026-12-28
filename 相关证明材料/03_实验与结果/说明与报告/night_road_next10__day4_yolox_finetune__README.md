# 第 4 天：416 YOLOX 夜间整图微调

本日使用官方 YOLOX-Nano 结构，把现行 ONNX 权重加载到融合 BatchNorm 的 PyTorch 模型，按日期和照片隔离训练 3 轮，再导出兼容当前入口的 ONNX。数据、权重加载、导出和道路评估共 46 项核验通过。

## 结论：不采用本轮微调模型

微调显著增加了夜间合适候选，从 9 增至 44，但最终选中且分对仍为 0；MIO 选中且分对从 10 降至 5。当前没有已确认无车夜景，误触发也无法验收。因此新 ONNX 只保留为开发实验，正式道路入口继续使用原 YOLOX-Nano、0.76 搜索区和原十分类。

## 数据

| 集合 | 照片 | 车辆对象 | 汽车 | 卡车 | 其他车辆 |
|---|---:|---:|---:|---:|---:|
| 训练 | 948 | 4,662 | 2,956 | 1,676 | 30 |
| 开发 | 152 | 1,324 | 729 | 576 | 19 |

- TrafficNight 训练使用 2023-10-26、2023-10-29，共 97 张；开发使用 2023-10-27、2023-11-01，共 44 张。三个历史留出日期未参与训练或选择。
- MIO 训练使用 851 张，开发使用 108 张；训练侧排除了第 1 天发现的 13 张内容重复图片。
- 训练与开发集按图片内容哈希检查，跨组重复为 0。
- 所有框来自第 1 天核对的 MIO 官方框或 TrafficNight JSON 对象，越界框裁剪到图像范围。
- 已确认无车图片为 0。没有把缺标图片当作负样本。

数据核验见 dataset_verification.json（dataset_verification.json）。

## 模型与训练

使用 YOLOX 官方代码（https://github.com/Megvii-BaseDetection/YOLOX） 的 YOLOX-Nano 结构，输入 1×3×416×416，输出 1×3,549×85，保持 80 类 COCO 顺序。车辆类别仍为 car、bus、truck。

现行 ONNX 的 113 个卷积按实际前向顺序加载到融合模型。加载后在 zeros、random、ramp 三种输入上与 ONNX Runtime 比较，最大绝对差为 0.00065、0.000022、0.00024，均在 0.001 浮点容差内。见 load_verification.json（load_verification.json）。

固定训练条件：

- 3 轮，batch size 8，AdamW，学习率 0.0001，权重衰减 0.0001。
- 冻结 CSPDarknet 主干，只训练 PAFPN 和检测头，共 447,871 个可训练参数。
- 每轮 851 张 MIO 加两份 97 张 TrafficNight，共 1,045 个训练样本。
- 每张图随机取 0.76 短边正方形区域，双线性缩放到 416；验证使用中央 0.76 区域。
- 随机种子 20261207，CPU 6 线程。

| 轮次 | 平均损失 | TrafficNight 对象召回 | MIO 对象召回 | 夜间汽车召回 | 夜间卡车召回 |
|---|---:|---:|---:|---:|---:|
| 基线 | - | 7.26% | 50.45% | 11.99% | 1.93% |
| 1 | 6.946 | 11.80% | 37.95% | 13.01% | 10.42% |
| 2 | 5.688 | 34.30% | 39.29% | 31.51% | 37.45% |
| 3 | 5.338 | 35.57% | 42.41% | 32.19% | 39.38% |

选择条件要求夜间对象召回提高且 MIO 对象召回不低于基线。三轮都不满足，因此没有产生 `best.pt`。第 3 轮在夜间和 MIO 对象召回上都优于前两轮，作为诊断候选导出，但没有被采用。

## ONNX 导出与同图核对

诊断模型导出为 yolox_nano_night_finetune.onnx（yolox_nano_night_finetune.onnx），3,723,946 B，输入输出形状与原模型一致。抽取 5 张 TrafficNight 和 5 张 MIO 开发图，同图比较 PyTorch 与 ONNX Runtime：

- 原始输出最大绝对差为 0.000096 以内。
- 80 类第一名不一致数为 0。
- 车辆置信度最大绝对差为 0.0000028 以内。

详见 export_verification.json（export_verification.json）。

## 道路入口评估

在 152 帧、182 个正确坐标目标上，使用相同 0.76 搜索区、0.10 候选阈值、0.20 裁剪阈值、中心先验优先级和原十分类。

| 指标 | 原模型 | 微调模型 | 变化 |
|---|---:|---:|---:|
| 全部合适候选 | 56 | 97 | +41 |
| 全部选中 | 37 | 40 | +3 |
| 全部选中且分对 | 10 | 5 | -5 |
| MIO 合适候选 | 47 | 53 | +6 |
| MIO 选中 | 32 | 33 | +1 |
| MIO 选中且分对 | 10 | 5 | -5 |
| 夜间合适候选 | 9 | 44 | +35 |
| 夜间选中 | 5 | 7 | +2 |
| 夜间选中且分对 | 0 | 0 | 0 |
| 2023-10-27 合适候选 | 0 | 5 | +5 |
| 2023-11-01 合适候选 | 9 | 39 | +30 |
| 候选框总数 | 2,985 | 2,608 | -377 |
| 无完整标注对应的候选 | 1,706 | 1,468 | -238 |
| 有错误候选的帧 | 99 | 88 | -11 |
| 定位成功帧 | 89 | 80 | -9 |
| 回退中央正方形视野的帧 | 63 | 72 | +9 |
| YOLOX 中位数 / P95 ms | 15.40 / 27.50 | 14.17 / 25.58 | 略快 |

逐车变化：

- 夜间新增合适候选 36 个、丢失 1 个；新增选中 5 个、丢失选中 3 个；选中且分对无新增也无丢失。
- MIO 新增合适候选 22 个、丢失 16 个；新增选中 19 个、丢失选中 18 个；新增分对 4 个、丢失分对 9 个。
- 夜间新增选中为 VT022_T02、VT026_T01、VT034_T01、VT036_T01、VT044_T01；丢失选中为 VT012_T01、VT018_T01、VT038_T01。
- MIO 丢失分对为 VM004_T01、VM008_T01、VM043_T01、VM053_T01、VM085_T01、VM093_T01、VM099_T01、VM106_T01、VM107_T01。

完整逐车结果见 evaluation/paired_changes.csv（evaluation/paired_changes.csv） 和 evaluation/night_changes.csv（evaluation/night_changes.csv）。评估核验见 evaluation/verification.json（evaluation/verification.json）。

## 为什么仍不采用

1. 夜间候选生成确实改善，合适候选从 9 增至 44，说明第 2 天定位到的低分问题可以通过训练缓解。
2. 但夜间最终分对仍为 0。新增选中没有转化为最终正确，分类与选框仍是瓶颈。
3. MIO 最终分对从 10 降至 5，不满足“不得以旧来源退步换收益”的采用条件。
4. 没有已确认无车夜景，无法确认误触发是否可接受。
5. 本轮只导出诊断候选，没有修改正式入口、权重或固件。

## 下一步

第 5 天回到十分类，固定板端权重，用正确坐标重做同一辆车的严格紧裁、1.24 倍上下文和训练标记取景，并单独测试保持宽高比。第 7 天可把本轮检测候选作为实验组合之一，但在无车误触发和 MIO 最终正确数问题解决前，不进入正式入口。

## 文件

| 文件 | 内容 |
|---|---|
| prepare_dataset.py（prepare_dataset.py） | 从第 1 天完整标注生成训练和开发集 |
| load_onnx_yolox.py（load_onnx_yolox.py） | 将现行 ONNX 权重加载到官方 PyTorch 模型 |
| train_yolox.py（train_yolox.py） | 三轮固定预算微调 |
| export_onnx.py（export_onnx.py） | 导出诊断 ONNX 并同图核对 |
| evaluate_finetune.py（evaluate_finetune.py） | 152 帧道路入口评估 |
| training_log.csv（training_log.csv） | 三轮损失和对象召回 |
| training_summary.json（training_summary.json） | 固定训练条件和基线 |
| evaluation/summary.json（evaluation/summary.json） | 道路指标、逐车变化和耗时 |
| evaluation/targets.csv（evaluation/targets.csv） | 微调模型逐目标结果 |
| dataset_verification.json（dataset_verification.json） | 数据划分与标签核验 |
| load_verification.json（load_verification.json） | 原 ONNX 权重加载核验 |
| export_verification.json（export_verification.json） | 新 ONNX 导出核验 |
| evaluation/verification.json（evaluation/verification.json） | 道路评估核验 |

## 复算命令

在 `01_项目源库_整合版` 下执行。官方 YOLOX 与依赖位于 `E:/codexproject/YOLOX` 和 `E:/codexproject/yolox_deps`。

```powershell
$env:PYTHONPATH='E:\codexproject\yolox_deps'
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/prepare_dataset.py
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/verify_dataset.py
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/load_onnx_yolox.py
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/train_yolox.py --epochs 3 --batch-size 8 --learning-rate 0.0001 --threads 6
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/export_onnx.py --checkpoint 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/epoch_3.pt
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/evaluate_finetune.py
python -B 03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune/verify_evaluation.py
```
