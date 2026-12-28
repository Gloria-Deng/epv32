# BDD100K Detection 2020 标签重试

## 结论

已取得 Kaggle 公开镜像中的 BDD100K Detection 2020 `det_val.json`，文件 65,897,652 字节，SHA-256 为 `1a1b42ff519fce67b03daf41c0122c81bc31452e333b7ccb956a0a5fd72ac04c`。按 `timeofday=night`、`scene` 为 `city street`、`highway` 或 `residential`，且 `labels` 中没有 `car/truck/bus/train/motor/bike` 筛选，正好得到审计中的 58 张。

当前旧版 53 张全部包含在这 58 张中，没有旧版独有图。Detection 2020 独有的 5 张已从同一 Kaggle 数据集取回原图并逐图复核。5 张都能看到远处车灯或疑似车辆灯光，不能确认无车，因此全部列为待定，不进入确认无车统计。

## 筛选与差集

| 项目 | 数量 |
|---|---:|
| `det_val.json` 图像帧 | 10000 |
| 夜间且道路场景 | 3868 |
| Detection 2020 无车辆检测标签候选 | 58 |
| 旧版候选 | 53 |
| 交集 | 53 |
| Detection 2020 独有 | 5 |
| 旧版独有 | 0 |

58 张按场景分布：城市道路 23、高速 29、住宅区 6。

Detection 2020 独有的 5 张：

- `b51daa04-f4e62d2f.jpg`
- `b9d42546-22bbbe03.jpg`
- `c3ac34e8-2701e034.jpg`
- `c55fef10-97ed70d9.jpg`
- `c5b7b466-eac86195.jpg`

## 逐图复核

5 张原图均用 `read_image` 逐张查看，并额外查看亮度 2.2 的复核副本。复核结果全部为待定：

| 照片 | 状态 | 原因 |
|---|---|---|
| `b51daa04-f4e62d2f.jpg` | 待定 | 高速远处可见车灯，不能排除车辆 |
| `b9d42546-22bbbe03.jpg` | 待定 | 远处路口可见对向车灯，不能排除车辆 |
| `c3ac34e8-2701e034.jpg` | 待定 | 路口中央有疑似车辆车灯，画面过暗 |
| `c55fef10-97ed70d9.jpg` | 待定 | 挡墙外亮斑可能是车灯，无法确认 |
| `c5b7b466-eac86195.jpg` | 待定 | 弯道和立交远处灯光可能是车辆，画面过暗 |

因此，58 张是“无车辆检测标注”的候选集合，不是 58 张人工确认无车图。新增 5 张不应直接加入确认无车组。

## 文件

- `detection2020_candidates.csv`：58 张候选及场景、天气、源标注对象数。
- `difference_added.csv`、`difference_removed.csv`：与旧版 53 张的差集。
- `difference_images.csv`、`difference_images.json`：5 张新增图的原图路径、字节数、尺寸和 SHA-256。
- `difference_review.csv`、`difference_review_summary.json`：逐图复核状态和原因。
- `summary.json`：标签文件哈希、筛选数量和差集。
- `sources.csv`：已尝试来源、URL、文件大小、哈希和具体结果。

原图在 `E:/codexproject/bdd2020_retry_download/difference_images/`。标签在 `E:/codexproject/bdd2020_retry_download/kaggle_candidate/bdd100k_det_20_labels_trainval/bdd100k/labels/det_20/det_val.json`。

## 来源核验

Kaggle 数据集页面：<https://www.kaggle.com/datasets/andreaperini/bdd100k>。文件清单中的准确路径为 `bdd100k_det_20_labels_trainval/bdd100k/labels/det_20/det_val.json`，清单记录大小 65,897,652 字节，与下载文件一致。文件含 10,000 帧，字段为 Detection 2020 的 `name/attributes/timestamp/labels`。

官方文档只给出 Detection 2020 标签包的 MD5 `b86a3e1b7edbcad421b7dad2b3987c94`，没有单独发布 `det_val.json` 的 SHA-256。本记录不声称 Kaggle 文件与官方压缩包逐字节相同；已核实的是文件结构、10,000 帧规模、筛选结果 58 张以及与旧版 53 张的精确差集。

其他来源均未提供可用 JSON：Berkeley 的 220M 包只有可视化 JPG；ETHZ 本机 DNS 不可达；S3 路径 404；ModelScope `val.zip` 只有旧版单文件标签；Hugging Face 主站不可达，镜像 `dronefreak/BDD100K` 明确是旧版逐图标签；夸克网盘列出的同样是 220M 可视化包；SysCV PCAN 的 COCO 标签 SharePoint 链接 404；GitHub 官方 release 无数据文件。

## 复算

在 `01_项目源库_整合版` 下执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/detection2020_retry/reproduce_candidates.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/detection2020_retry/fetch_difference_images.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day11_independent_night/detection2020_retry/review_difference.py
```
