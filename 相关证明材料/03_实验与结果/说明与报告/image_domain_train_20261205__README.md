# 在同一套 12×12 网络上训练小图与道路图

## PYNQ-Z2 实板结果

四套重训权重各在同一批 26,712 张图片上运行，全部类别分数与电脑端整数计算逐图相同。各模型均在 30.303 MHz 执行一次 12×12 推理。第二层为 29,579 周期，整网均值约 50,176 周期、约 1.656 ms，第 95 百分位均为 50,180 周期。常驻程序为 22,552 字节，静态占用 29,668 字节，可用栈 18,972 字节。AutoTile 的 29 项现有检查通过。逐来源实板结果（board_by_source.csv） · 逐类别对照（board_by_class.csv） · 逐图实板输出（board_per_image.zip）

| 识别权重 | CIFAR-10，10,000 张 | CIFAR-10.2，2,000 张 | NICO++ 户外，1,268 张 | BDD100K 新图，292 张 | 其中卡车，112 张 |
|---|---:|---:|---:|---:|---:|
| 赛用 10×10 均衡 | 6,140 | 984 | 175 | 40 | 33 |
| 原户外 12×12 | 5,971 | 922 | 206 | 60 | 42 |
| 上一轮只重训汽车与卡车 | 5,980 | 955 | 211 | 94 | 57 |
| 原 CIFAR-10.2 车辆优先 | 5,975 | 985 | 185 | 44 | 31 |
| CIFAR-10.2 起点，普通重训 | 5,772 | 936 | 263 | 144 | 59 |
| CIFAR-10.2 起点，学习已有分数 | 5,839 | 946 | 225 | 121 | 62 |
| 户外起点，普通重训 | 5,829 | 939 | 214 | 151 | 58 |
| 户外起点，学习已有分数 | 6,002 | 947 | 191 | 125 | 52 |

可选车载档采用开发集中认对车载图最多的一套，即 CIFAR-10.2 起点的普通重训。采用普通取景时，它在新 BDD100K 图上相对上一轮改对 72 张、改错 22 张，净增 50 张，提高 17.12 个百分点。汽车 37→85，卡车 57→59。原 233 张 BDD100K 图提高 51 张，KITTI 由 46 到 96 张，NICO++ 户外由 211 到 263 张。新车载图中，户外起点的普通重训正确数最高，认对 151 张。CIFAR-10.2 的最高重训成绩为 947 张，仍比赛用 984 张少 37 张。赛用 10×10 权重继续用于常规档。新车载图按道路与时段统计（new_bdd_by_road_and_time.csv） · 新车载图逐图对照（new_bdd_per_photo.csv）

在两组配对比较中，加入已有模型分数后，CIFAR-10.2 分别比同起点普通训练多认对 10 和 8 张，新车载图分别少认对 23 和 26 张。从 CIFAR-10.2 起点出发时，这种做法在新车载图上认对 62 张卡车，为本轮最高。四套试验权重、固件复建参数和选参结果均保留。四套权重（weights/）

## 正常入口

在工程根目录用同一个命令选择车载档。将 `$photo` 换成输入照片。可在同一连接传入图片和普通 WAV。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -InputPath $photo
```

在独立解压目录重建五份固件，均与包内逐字节相同。解压目录运行普通照片、普通短语音和连续录音，并复测 292 张车载图。图片分数和各层周期逐项一致。解压复验（unpacked/README.md）

## 数据与训练

对照使用原两层卷积和四区最大值、均值分类器。两个起点分别沿用 CIFAR-10.2 车辆优先权重和原户外权重补训版本。每个起点做两次训练，每次抽取相同的图片，使用相同的翻转、学习率和训练步数。普通训练使用类别标注。另一组同时学习各图源上已有模型的分类分数，已有模型在该图判断正确时才使用其分数。CIFAR-10 使用正式 10×10 权重，CIFAR-10.2 使用其车辆优先权重，NICO++ 和 BDD100K 使用上一轮车辆重训权重。训练发生在电脑上，导出的仍是一套 12×12 INT8 权重。训练代码（train_domains.py） · 跨组识别研究（https://arxiv.org/abs/1911.08731）

BDD100K 训练及开发图出自官方训练标注，按原始帧名在镜像取图。将文件名中第一个连字符前的片段编号作为分组，同组只能用于一个用途。训练和开发排除验证来源的编号前缀。新评估进一步排除前一轮已复验的 233 张图及其编号前缀。用普通取景和车框附近的两份缩略图一起检查高度相似的照片。最终有 1,040 张训练图和 240 张开发图，两组汽车和卡车各半，新评估包含 180 张汽车和 112 张卡车。1,572 张图的编号前缀各不相同。图片范围、类别和参与用途可逐张查询。图片划分（partitions.csv） · 取图和划分程序（prepare_bdd.py） · BDD100K 官方资料（https://github.com/bdd100k/bdd100k） · 训练图片镜像（https://huggingface.co/datasets/ChaymaeRami/BDD100kSubset）

车载训练图片大部分使用正式入口的中心方形，约四分之一按照标注框放大。同一起点的两组使用相同的放大和普通样本。评估只用普通取景。CIFAR-10.2 采用作者独立的 10,000 张训练部分，工程原来划分 8,000 张用于训练、2,000 张用于选参，比赛对照的 2,000 张官方测试图单独保留。CIFAR-10.2 原划分（../image_cifar102_adaptation_20261205/README.md）

用六个来源的开发图比较第 2 和第 4 轮，各试原训练起点与新权重按 0.55 和 1.0 两种比例插值。排序侧重 CIFAR-10.2、BDD100K 的整体和卡车正确率，同时考虑 CIFAR-10、STL-10、NICO++、COCO 的变化。四套权重分别由两个起点及各自训练方式在开发集选定。运行实板后的新评估结果用于检验这些固定选择。开发集结果（development.csv） · 选定设置（selected.csv） · 权重插值方法（https://openaccess.thecvf.com/content/CVPR2022/html/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.html）

补做只更新汽车和卡车两个分类行的试验，从 CIFAR-10.2 原车辆优先权重出发，底层卷积和其他八行保持固定。CIFAR-10.2 开发集原权重认对 976 张，改过的候选最高为 975 张，此时 BDD100K 开发集从 27 到 29 张。把 BDD100K 提高到 76 张的候选，CIFAR-10.2 开发集为 941 张。按先保住 CIFAR-10.2 整体和卡车正确数、再比较其他图源的顺序，选中原权重，它也在实板对照中完整运行。双行试验代码（fit_vehicle_head.py） · 全部开发结果（head_development.csv）

## 复跑

从源码根目录运行。以前一轮道路复验的工作目录为 `$street`，其中保留其车载图输入以及从图片镜像下载的 `bdd-samples.json`。此前道路取图命令（../image_road_views_20261205/README.md）

```powershell
$study = '03_实验与结果/results/bench/image_domain_train_20261205'
$work = 'E:/codexproject/epv32_domain_train_20261205'
$street = 'E:/codexproject/epv32_road_views_20261205'
$context = 'E:/codexproject/epv32_context_images_20261205'
$scale = 'E:/codexproject/epv32_subject_scale_20261205'
$margin = 'E:/codexproject/epv32_vehicle_margin_20261205'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$coco = 'E:/codexproject/epv32_source_robustness_20261205'
$cifar = 'E:/codexproject/epv32_firmware_inference/cifar10-train.parquet'
$stl = 'E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz'
New-Item -ItemType Directory -Force $work | Out-Null
# 原始数据位于 G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_domain_train_20261205/official-labels.zip
python -B "$study/prepare_bdd.py" --labels 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_domain_train_20261205/official-labels.zip' --shards "$study/shard_starts.csv" --val-metadata "$street/bdd-samples.json" --past-manifest "$street/dashcam/photos.csv" --past-photos "$street/dashcam/road.npz" --out "$work/sets"
python -B "$study/train_domains.py" --cifar $cifar --stl $stl --shift-train "$shift/cifar102_split_train.npz" --shift-dev "$shift/cifar102_split_dev.npz" --context-train "$context/sets/train.npz" --context-dev "$context/sets/development.npz" --coco-train "$coco/coco_train.npz" --coco-dev "$coco/coco_dev.npz" --bdd "$work/sets" --out "$work/weights" --epochs 4 --threads 6
python -B "$study/board_domains.py" prepare --old "$context/board/board_inputs.npz" --coco "$scale/sets/full_scene.npz" --open "$scale/sets/open_full_scene.npz" --kitti "$margin/sets/kitti_full.npz" --street $street --holdout "$work/sets/holdout.npz" --out "$work/board"

& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath "$work/board/fresh.npz" -ImageResults "$work/board/fresh_default.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_context_30mhz -ImageTestPath "$work/board/new_bdd.npz" -ImageResults "$work/board/new_outdoor.csv"
$bundles = [ordered]@{
    road_rows = '03_实验与结果/results/bench/image_vehicle_margin_20261205/weights/retain_ordinary'
    small_base = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
    small_ordinary = "$work/weights/small_ordinary"
    small_teachers = "$work/weights/small_teachers"
    road_ordinary = "$work/weights/road_ordinary"
    road_teachers = "$work/weights/road_teachers"
}
foreach ($model in $bundles.Keys) {
    $location = "$work/firmware/$model"
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $bundles[$model] -OutputDirectory $location
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$location/shared"
    $inputFile = if ($model -eq 'road_rows') { 'new_bdd' } else { 'combined' }
    $outputFile = if ($model -eq 'road_rows') { 'new_road_rows' } else { $model }
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory "$location/shared" -ImageModelDirectory $bundles[$model] -ImageTestPath "$work/board/$inputFile.npz" -ImageResults "$work/board/$outputFile.csv"
}
python -B "$study/board_domains.py" summarize --board "$work/board" --partitions "$work/sets/partitions.csv" --out "$work/summary"
```

复跑分类行试验时，把上方训练命令中的 `train_domains.py` 换成 `fit_vehicle_head.py`，去掉 `--epochs 4 --threads 6`，输出 `head_development.csv` 和 `head_selected.csv`。
