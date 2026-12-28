# 车载取景耗时与换图源复验

这次固定 PYNQ-Z2 的 12×12 分类权重、主频和推理次数。比较三种电脑端定位设置，再把原 416×416 取景中的 RGB 解码改为直接复用原图像素。定位器只决定道路照片的取景区域，十类结果仍由 RV32IM 核计算。上一轮车载取景实板结果（../image_vehicle_locator_20261205/README.md）

## 缩小定位输入的实板结果

从发布的 YOLOX-Nano 导出 224、288、352、416 四种输入尺寸，共用卷积权重。另用 BDD100K 训练组的 128 张图做三种尺寸的卷积量化。四线程 ONNX Runtime 在 240 张开发图上的定位中位数，416 浮点为 8.63 ms，288 浮点为 4.63 ms，288 整数量化为 6.54 ms。开发集正确数分别为 129、130、120 张。根据开发集选取 288 固定档，以及置信分低于 0.55 或估计主体边长小于画面 14% 时从 224 切回 416 的配置。独立样本在选好配置以后才上板执行。开发集结果（development.csv） · 选定配置（selected.csv） · 公开模型导出说明（https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md） · ONNX Runtime 的卷积量化说明（https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html）

| 图源 | 照片数 | 普通取景 | 416 固定 | 288 固定 | 224 视需要回到 416 |
|---|---:|---:|---:|---:|---:|
| BDD100K 原批次 | 292 | 144 | 166 | 149 | 160 |
| A2D2 | 329 | 52 | 106 | 99 | 102 |
| IRUVD | 107 | 19 | 67 | 65 | 69 |
| BDD100K 新视频组的小车辆 | 93 | 50 | 57 | 52 | 57 |

原三批 728 张中，288 认对 313 张，比 416 少 26 张。224 配置中 273 张重新定位，认对 331 张，比 416 少 8 张，较慢的请求有两次定位的成本。新 BDD100K 批次从未进入模型训练、量化或设置选择，来自 93 个此前未使用的视频组，含 80 张汽车、13 张卡车，主体占普通画面面积 0.4%–6.5%。416 和 224 按需配置在其中都认对 50 张汽车、7 张卡车，288 为 46 张汽车、6 张卡车。正式档采用 416 固定输入。两批实板对照（board_by_source.csv） · 逐图实板输出（board_outputs.zip） · 新照片编号（fresh_bdd_photos.csv） · BDD100K 作者资料（https://github.com/bdd100k/bdd100k）

## 保留 416 输入的耗时改动

原先的 RGB 照片会先做方向处理并复制图像，再转换成 RGB。已经采用正常方向的 RGB 图可直接用于定位和取景。带旋转标记或其他色彩模式的照片仍使用原转换方法。定位线程由四个调到最多六个。使用同一批预处理张量来回运行，416 定位推理中位数从 7.58 降到 6.53 ms。CPU 线程数较少时使用实际可用的线程数。Pillow 方向处理（https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose） · ONNX Runtime 线程设置（https://onnxruntime.ai/docs/performance/tune-performance/threading.html）

821 张保留外圈和 728 张直接裁取的 32×32 图逐像素一致。1,549 次板上推理的十类分数、分类、各层和整网周期也逐项一致。第二层均为 29,579 周期，整网平均约 50,175 周期。输入及实板比较（exact_input_check.csv）

从四批照片各取 12 张。用正常命令预热后按前版、本版、本版、前版的顺序运行，在同一台电脑和同一块板上对每张计时两次。96 个配对全部返回同一分类、分数和芯片周期。照片读取到结果返回的中位数由 35.25 降到 30.45 ms，第 95 百分位由 93.42 降到 79.60 ms。67 个配对更快。单张返回时间（paired_file_timing.csv） · 按图源汇总（paired_file_summary.csv）

| 图源 | 样本时间数 | 前版中位数 | 本版中位数 | 前版第 95 百分位 | 本版第 95 百分位 |
|---|---:|---:|---:|---:|---:|
| BDD100K | 24 | 32.78 ms | 25.17 ms | 38.50 ms | 31.77 ms |
| A2D2 | 24 | 79.74 ms | 70.55 ms | 114.08 ms | 83.49 ms |
| IRUVD | 24 | 36.96 ms | 37.06 ms | 48.08 ms | 42.34 ms |
| BDD100K 新小车辆 | 24 | 22.38 ms | 22.42 ms | 26.46 ms | 26.65 ms |

## 解压工程复验

独立解压后用正常命令提交四张保留外圈照片和三张直接裁取照片。每张的分数、结果和周期与整批实板输出逐项一致。常规命令依次提交鹿图、短语音、同一张鹿图，返回 `deer`、`yes`、`deer`。前后两张鹿图分数相同，均为 33,712 周期。包内 140 份板卡配置和推理固件与上一版逐字节相同。AutoTile 现有 29 项用例通过。解压目录实板结果（unpacked_board.csv）

原 38 分 49 秒混噪录音从这份解压工程重新上板。正式语音设置命中 68 / 192，混噪命中 28 / 96，两类误触发为 6 次和 0 次。9,313 窗的 111,756 个分类分数和每窗触发决定逐项符合电脑复算，也与此前实板结果逐项相同。板上处理耗时 100.309 秒。混噪复测统计（original_mixed_result.csv） · 逐窗实板输出（original_mixed_capture.zip）

## 复跑

从源码根目录运行。前一轮取景照片在 E 盘对应目录中复用。额外的模型导出依赖 `onnx`，日常照片入口不需要重新导出。

```powershell
$study = '03_实验与结果/results/bench/image_vehicle_latency_20261205'
$work = 'E:/codexproject/epv32_vehicle_latency_20261205'
$old = 'E:/codexproject/epv32_vehicle_locator_20261205'
$bdd = 'E:/codexproject/epv32_domain_train_20261205'
$road = 'E:/codexproject/epv32_road_views_20261205'
$weights = '03_实验与结果/results/bench/image_domain_train_20261205/weights/small_ordinary'
New-Item -ItemType Directory -Force "$work/sets" | Out-Null
Copy-Item "$old/sets/*.csv" "$work/sets"
python -B "$study/prepare_fresh_bdd.py" --source-meta "$road/bdd-samples.json" --prior-partitions "$bdd/sets/partitions.csv" --older-photos "$road/dashcam/photos.csv" --photos "$work/photos" --out "$work/sets/fresh_bdd.csv"
python -B "$study/build_locator_variants.py" --out "$work/models" --training "$work/sets/training.csv"
python -B "$study/study_latency.py" select --sets "$work/sets" --models "$work/models" --classifier $weights --out "$work/eval"
python -B "$study/study_latency.py" pack --sets "$work/sets" --models "$work/models" --out "$work/eval" --subsets bdd_held a2d2 iruvd fresh_bdd
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$work/eval/board_inputs.npz" -ImageResults "$work/eval/board.csv"
python -B "$study/study_latency.py" summarize --capture "$work/eval/board.csv" --out "$work/eval"
```

直接提交原始道路照片时使用 `& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Context -InputPath $photo`。若要计量整条处理链，同一输入预热后，分别从前一工程包与本次工程包解压目录运行相同命令，取每张的 `elapsed_ms`。
