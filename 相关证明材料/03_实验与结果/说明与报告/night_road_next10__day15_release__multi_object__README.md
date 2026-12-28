# NAT2021 十二帧多目标道路评估

本目录评估可选多框模式和受限局部搜索。正式入口已接入可选 `--road-max-objects 1/2/3`，默认 1，继续调用旧 `RoadPreparation.prepare`；受限局部搜索只留在本目录的离线实验，未接入正式 API。

## 结论

两个现有十分类档在 12 帧、24 个人工车辆框上的多框结果相同：

| 口径 | 车辆框数 |
|---|---:|
| 全部原始候选，置信度 >= 0.10，IoU >= 0.50 | 15/24 |
| 有效候选，置信度 >= 0.20，IoU >= 0.50 | 14/24 |
| 去重并按置信度排序后前 1 框覆盖 | 4/24 |
| 前 2 框覆盖 | 7/24 |
| 前 3 框覆盖 | 10/24 |
| 前 1 框送十分类后认对 | 2/24 |
| 前 2 框送十分类后认对 | 5/24 |
| 前 3 框送十分类后认对 | 6/24 |
| 旧单框规则送十分类后认对 | 4/24 |

前 3 框在 6 张有车图中仍有 4 张至少认对一辆，没有达到 6/24 的单框帧数上限。置信度排序的前 1 框与旧中心优先规则不同，所以认对 2 个，不代表旧默认行为改变；旧默认逐图像素、十分类分数和选框均与归档结果一致。

局部搜索只在正常 0.76 定位完全无原始候选时触发：N01006 两帧和 N04013 三帧，共 5 帧。每帧检查 4 个 560×360 像素重叠局部，最多保留 3 个候选，共增加 20 次定位前向。N01006_0002 得到 2 个局部候选，但十分类没有认对；其他触发帧没有达到 0.20 的局部候选。局部搜索新增认对 0，新增无车误报 0。它是额外搜索实验，不能写成定位器已经改进。

两个档的基础多框输出在 6 张无车图上分别报车 0/6 和 1/6，局部搜索没有新增报车。每帧基础分类次数为 1 到 3，加入局部搜索后共 22 次，平均 1.83 次，最多 3 次。

## 坐标与 14/15 的差别

主表沿用现有 `candidate_pixels` 的 0.76 中央正方形搜索视图坐标，以复现归档候选表和道路评分。定位器用 `ImageOps.fit` 把该视图缩到 416×416，归一化框不能直接乘原图宽高。

历史 15/24 是全部原始候选中的几何覆盖，置信度只要求达到定位器的 0.10。达到正式裁剪阈值 0.20 后为 14/24。差别来自 `nat2021_N01001_0002_T02`：它有 IoU 达标的原始候选，但最高对应置信度约为 0.111，低于 0.20，因此不计入有效候选覆盖。第 14 天标注曾使用定位器候选辅助复核，主表覆盖率不能解释为无辅助标注下的定位器泛化能力。

## API

`RoadPreparation` 新增构造参数 `max_objects=1`，只允许 1、2、3。它不改变旧 `prepare(stream, size)` 的签名、返回二元组或行为。

```python
preparation = RoadPreparation("aerial", max_objects=3)
objects = preparation.prepare_objects(stream, size)
# preparation.prepare_many 是同一 API 的别名
for item in objects:
    pixels = item["pixels"]
    selection = item["selection"]
    target_supported = item["target_supported"]
```

每个返回值包含：

- `pixels`：可直接送现有十分类的方形 INT8 输入。
- `selection`：保留旧单框字段，并增加 `object_index` 和 `is_fallback`。多框位置沿用旧 `candidate_pixels` 坐标约定。
- `target_supported`：自动航拍入口为 `None`，与旧入口一致。

`max_objects=1` 时，`prepare_objects` 的选框、像素和分数与 `prepare` 完全一致。2、3 框时先取置信度 >= 0.20 的候选，按置信度降序排列，IoU >= 0.50 的同车重叠框只保留最高分框。每次调用只解码和定位一次，再分别取景和量化。无合格候选时返回一个 `found=False`、`is_fallback=True` 的整图回退项，让调用方继续区分未定位和车型未确认。当前 API 只支持自动航拍入口。

## 文件

- `evaluate_multi_object.py`：纯主机评估和兼容性核对。
- `summary.json`：汇总、坐标口径、局部搜索参数和耗时。
- `per_image.csv`：逐帧覆盖、分类次数、误报和耗时。
- `per_object.csv`：逐框来源、置信度、位置、十分类分数和预测。
- `per_target.csv`：24 个标注在原始候选、前 1/2/3 框、旧单框和局部搜索下的归属与认对。
- `raw_candidates.csv`：本次正常定位的原始候选，使用现有道路评分的 0.76 正方形视图坐标。
- `compatibility.json`：旧入口分数、选框、原始候选和 `max_objects=1` 的逐项核对。
- `cli_integration.md`：正式入口的 API 接入说明。

正式入口示例：

```powershell
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz `
  -RoadFraming Aerial -RoadOutput Located -RoadMaxObjects 3 `
  -InputPath 03_开发复现/航拍样本/final_images/00967_NAT2021_test_N01008_0_t0000.jpg
```

已用新夜间常驻实板验证同一原图输出 3 个对象、3 次分类，整请求 67.571 ms；默认单框协议不变。

## 复跑

在 `01_项目源库_整合版` 执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/multi_object/evaluate_multi_object.py
```

原图默认从工作区 `03_开发复现/航拍样本/final_images` 读取。也可用 `--data-root` 指定只含这些 JPG 的目录，用 `--out` 指定结果目录。`--no-local-search` 可以只复算基础多框结果。

本次结果是主机整数参考分类，不包含 PYNQ 传输、板端等待或板内周期。耗时来自单次评估运行，只用于说明成本量级，不作为稳定性能基准。
