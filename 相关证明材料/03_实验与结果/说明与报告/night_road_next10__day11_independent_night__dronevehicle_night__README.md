# DroneVehicle-Night 航拍无车样本取得记录

## 结论

已取得 DroneVehicle-Night V2 的 25 张官方空标注候选图，并逐图查看 RGB 原图；对过暗图像同时查看同帧红外图辅助判断。复核结果为确认无车 18 张、确认有车 5 张、待定 2 张。5 张有车候选的官方标签为空，证明不能把空标注直接当作无车。

另外下载并查看了 26 张相邻帧，用于核对拍摄序列。18 张确认无车图都是序列中的单帧，相邻帧已出现车辆或仍待定；没有取得完整无车序列。因此这 18 张只建议用于最终评估，不用于训练，也不能称为序列级无车数据。

本次交付 51 张 RGB 图、835 个官方 OBB 框。25 张候选图本身全部为零框；835 个框来自 26 张序列上下文图。`verification.json` 的 41 项检查全部通过。

## 来源和下载方式

- 官方仓库：https://github.com/bsfsf/DroneVehicle-Night
- 作者发布页：https://www.scidb.cn/detail?dataSetId=19bef4848c2c4a7d8bdb63896670f96c
- DOI：https://doi.org/10.57760/sciencedb.32435
- 版本：V2，许可 CC BY-NC-SA 4.0。
- 官方仓库只有 README，没有 release，也没有标注样例。README 给出的百度网盘页面可达但未完成下载；Google Drive 在本机连接超时。
- 作者发布页的文件接口返回两个 ZIP。主包 `DroneVehicle-night.zip` 为 8,325,770,544 字节。本次通过 HTTP Range 读取 ZIP 中央目录，并只下载候选图和序列上下文图，没有下载完整 8.3 GB 包。

完整 URL、取得内容和核实状态见 `sources.csv`。

## 数据包实际结构和标注格式

主包共有 68,952 个文件：34,476 张 JPG 和 34,476 个 TXT，RGB 与红外各一半。RGB 目录为：

- `DroneVehicle-night/rgb/image/{train_img,val_img,test_img}`
- `DroneVehicle-night/rgb/label/{train_labelTxt,val_labelTxt,test_labelTxt}`

全部 17,238 个 RGB 标签已扫描，坏行 0。每行 OBB 标注有 10 个字段：

`x1 y1 x2 y2 x3 y3 x4 y4 class official_flag`

四个角点坐标是原图像素。类别实际写作 `car`、`truck`、`bus`、`van`、`feright_car`。`annotations.csv` 保留原始类别和官方标志，并把汽车映射为 `final_class_id=1`、卡车映射为 `final_class_id=9`，其他类别留空。

V2 包内 RGB 标注实际类别数量为 car 279,179、truck 13,185、feright_car 11,739、bus 11,123、van 8,118，合计 323,344。README 写明五类合计 276,819，二者不一致。本记录保留实际扫描结果，不擅自解释差异。

## 候选图复核结果

25 张候选图均来自官方空 TXT。每张 RGB 原图都用 `read_image` 实际查看；过暗图再查看同帧红外图。查看记录和理由见 `candidate_review.csv`。

| 结果 | 数量 | 文件 |
|---|---:|---|
| 确认无车 | 18 | train/00810、09630、10753、12503、13489、14798、15167、15970、16069、17554、17726；test/05942、06074、06489、07060、07339、07972；val/01320 |
| 确认有车 | 5 | train/08059；test/00218、00241、00510、07245 |
| 待定 | 2 | train/15521；test/08369 |

确认无车的 18 张中，2 张为高置信，16 张为中等置信。中等置信图在 RGB 中很暗，但同帧红外图显示道路、场地或建筑区域，未见车辆热特征。待定 2 张在 RGB 和红外图中都有无法分辨的小光点，未计入无车统计。

## 序列隔离结果

官方包把文件重排为五位数字，没有给出原始拍摄序列名。25 张候选图的 EXIF 均为空，拍摄日期和相机型号也无法核实。因此 `official_sequence_name`、`capture_date`、`camera_model` 全部明确写为 `unknown`。

本次用相邻帧的视觉连续性建立 25 个临时序列组，序列 ID 形式为 `dvn_<split>_<file_id>_visual`。它不是官方序列号，只用于避免把同一拍摄序列拆到不同用途。26 张上下文帧中，22 张确认有车、4 张待定。

| 项目 | 数量 |
|---|---:|
| 临时序列组 | 25 |
| 完整无车序列 | 0 |
| 含已确认车辆上下文的序列组 | 21 |
| 原始序列名已知 | 0 |
| 拍摄日期已知 | 0 |
| 相机型号已知 | 0 |

逐序列文件、数量和用途见 `sequence_manifest.csv`。18 张确认无车候选的 `recommended_use` 均为 `final_eval_only`；有车和待定候选均为 `exclude`。

## 文件说明

- `images.csv`：51 张 RGB 图的来源、本地路径、SHA-256、官方框数、视觉复核状态、置信度、序列和用途。
- `annotations.csv`：835 个官方 OBB 框，保留四角坐标、原始类别、官方标志和十类映射。
- `sequence_manifest.csv`：25 个临时序列组的帧清单、无车/有车/待定数量、官方框数和完整无车序列判断。
- `candidate_review.csv`：25 张空标注候选的逐图复核记录。
- `confirmed_no_vehicle.csv`：18 张确认无车候选，供最终评估程序直接读取。
- `review_records.csv`：51 张图的完整复核记录。
- `sources.csv`：官方仓库、发布页、DOI、文件接口和下载 URL。
- `summary.json`：机器可读数量汇总。
- `verification.json`：41 项文件、数量、哈希和标注检查结果。

RGB 候选图在 `E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates/`，序列上下文图在 `E:/codexproject/night_independent_20261207/dronevehicle_night/no_car_neighbors/`，辅助红外图在 `E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_ir/`。

## 复现

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/remote_zip.py --json-out E:/codexproject/night_independent_20261207/dronevehicle_night/archive_summary.json
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/scan_annotations.py --csv-out E:/codexproject/night_independent_20261207/dronevehicle_night/annotation_scan.csv --summary-out E:/codexproject/night_independent_20261207/dronevehicle_night/annotation_scan_summary.json
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/fetch_members.py --scan-csv E:/codexproject/night_independent_20261207/dronevehicle_night/annotation_scan.csv --out-dir E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates --all-empty --manifest-out E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_manifest.csv
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/fetch_members.py --scan-csv E:/codexproject/night_independent_20261207/dronevehicle_night/annotation_scan.csv --out-dir E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_ir --all-empty --ir --manifest-out E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_ir_manifest.csv
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/build_deliverables.py --candidate-manifest E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_manifest.csv --context-manifest E:/codexproject/night_independent_20261207/dronevehicle_night/no_car_neighbors_manifest.csv --extra-context-manifest E:/codexproject/night_independent_20261207/dronevehicle_night/no_car_neighbors_extra_manifest.csv --ir-manifest E:/codexproject/night_independent_20261207/dronevehicle_night/empty_candidates_ir_manifest.csv --out-dir 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night/verify_deliverables.py --out-dir 03_实验与结果/results/bench/night_road_next10/day11_independent_night/dronevehicle_night
```

相邻帧下载清单和复核状态写在 `build_deliverables.py` 中，复现时按同一清单下载即可。

## 待确认事项

- 没有完整无车序列。18 张确认无车图只能作为序列内单帧最终评估样本，不能用于序列级无车结论或训练。
- 原始拍摄序列名、日期、相机型号和精确拍摄角度均未发布，当前序列 ID 是视觉连续性临时分组。
- 16 张确认无车图依赖红外辅助判断，置信度为中等；若最终评估要求仅凭 RGB 可辨识，应只使用高置信的 train/00810 和 train/09630，或安排人工现场复核。
- README 的类别总数与 V2 包实际扫描结果不一致，需要作者解释。
