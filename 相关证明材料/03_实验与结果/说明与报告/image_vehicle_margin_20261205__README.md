# 道路照片中的汽车与卡车识别

后续逐帧复查表明，本页按 KITTI 官方 `Truck` 计数的 82 帧中，56 帧属于同一行车段的同一辆红色货车，另有 13 帧从原图可辨为公交车。以前的逐帧正确数适用于本样本，解读跨车辆表现时应同时查看逐录像对照。 逐帧复查（../image_vehicle_view_20261205/kitti_vehicle_review.csv）

## PYNQ-Z2 实板结果

用四套新权重分别完成 26,207 次单遍推理，包含原 25,577 张图和 210 张道路照片的三种输入。全部分类分数通过电脑整数计算逐张核对。表格统计认对张数，KITTI 一行使用普通照片取景。全部图源及改对改错张数（board_by_source.csv） · 逐类结果（board_by_class.csv） · 逐图实板输出（board_per_image.zip）

| 图源 | 图片数 | 赛用 10×10 | 原户外权重 | 原户外权重普通训练 | 原户外权重难例训练 | 上次补训权重 | 上次权重普通训练 | 上次权重难例训练 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 10,000 | 6,140 | 5,971 | 5,909 | 5,958 | 6,037 | 5,980 | 5,995 |
| CIFAR-10.2 | 2,000 | 984 | 922 | 904 | 912 | 957 | 955 | 951 |
| NICO++ 户外 | 1,268 | 175 | 206 | 213 | 212 | 196 | 211 | 207 |
| COCO 和 Open Images 全景 | 664 | 175 | 202 | 198 | 201 | 202 | 208 | 206 |
| KITTI 道路原图 | 210 | 17 | 20 | 49 | 29 | 27 | 46 | 36 |

原户外权重经普通训练，在 KITTI 净增 29 张，准确率提高 13.81 个百分点。汽车从 13 / 128 到 30 / 128，卡车从 7 / 82 到 19 / 82。40 段行车录像中 14 段改善、25 段持平、1 段退步。卡车净增的 12 张中有 8 张来自同一段录像。CIFAR-10.2 同时少认对 18 张，CIFAR-10 少认对 62 张。从上次补训权重出发做普通训练，KITTI 净增 19 张，NICO++ 净增 15 张，两批全景净增 6 张，CIFAR-10.2 少 2 张，CIFAR-10 少 57 张。这一路的 KITTI 卡车增量分布在 5 段录像，最多的一段增加 5 张。逐段录像结果（road_by_drive.csv） · 按可见车辆面积拆分（board_by_road_size.csv）

难例训练相对同起点的普通训练，在 KITTI 分别少认对 20 张和 10 张。由上次补训权重出发，难例训练把 NICO++ 中卡车错报成汽车的次数从原来的 90 次降到 80 次，NICO++ 总正确数比普通训练少 4 张。赛用包采用已实板验收的 10×10 配置。四套研究权重均可用工程原命令构建和复测。

四套新权重共用同一 FPGA 配置和 30.303 MHz 实测主频。逐张测得第二层均为 29,579 周期，整网平均约 50,176 周期，约 1.656 ms，第 95 百分位均为 50,180 周期。常驻固件均为 22,552 字节，静态占用 29,668 字节，可用栈 18,972 字节。与各自起点相比，更新车辆权重后的整网平均周期差小于 1 周期。原 12×12 内核的每张 1,370 周期节省已在 24,913 张固定权重对照上确认。四套权重重新训练后逐字节一致，AutoTile 现有 29 项检查通过。另取 24 张原版 PNG，普通照片入口生成的 10×10 和 12×12 输入分别与同图批量入口逐字节相同。卷积固定权重实板对照（../image_context_20261205/README.md）

## 为什么普通道路照片容易认错

普通取景后，汽车框和卡车框的面积中位数分别只有 4.42% 和 3.17%。卡车框投影到 12×12 输入上相当于约 4.6 个像素的面积。赛用 10×10 在 82 张卡车原图中认对 9 张，其中 37 张判为马、27 张判为飞机。原户外 12×12 在同一批图里将 39 张判为马、28 张判为飞机。这与 NICO++ 户外卡车频繁被判为汽车属于两个不同的困难。逐张道路图预测（road_per_photo.csv） · NICO++ 误判分布（../image_subject_scale_20261205/board/board_by_class.csv）

对相同 210 张照片，赛用档从普通取景的 17 张正确提高到放大车辆后的 112 张，框外模糊后的正确数为 6 张。82 张卡车分别认对 9、68、1 张。放大时主体分得更多输入像素，画面范围也收窄。保持车框位置和尺寸而只模糊框外时，这批图的识别更差。每张道路图的三个视图对照（road_view_comparison.csv）

## 数据与训练

从 KITTI 已公开标注的道路图像中选取 210 张照片，其中汽车 128 张、卡车 82 张。用工程普通入口的中心方形取景。纳入的车辆框至少保留原面积的 85%，高度至少 25 个原始像素，排除明显截断或遮挡的车辆，以及有另一种大车辆占据相近面积的画面。固定选择顺序，去除极为相似的缩略图。主体框占输入面积 1.6%–15% 时记为小主体，其中汽车 80 张、卡车 80 张。这些照片只用于评估本工程。通过官方开发资料对应回原行车录像，210 张图分布在 40 段录像中，卡车来自其中 8 段。照片编号及取样（kitti_photos.csv） · KITTI 取样程序（prepare_kitti_vehicles.py） · KITTI 官方资料（https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d）

每张道路照片生成三个成对输入。普通照片沿用中心方形取景。车辆放大版以标注框为中心重新取景。框外模糊版沿用普通画面，先模糊再按原像素位置还原车辆框内的像素。车辆放大同时改变车辆尺寸和画面范围。框外模糊保留车辆框像素和位置，也保留了框外低频颜色与布局。逐图分类和汽车卡车分差（road_per_photo.csv）

从 Open Images 官方验证部分另取 106 张汽车和卡车原图，包含 80 张汽车和 26 张卡车。排除工程此前使用过的 Open Images 图号、对应的 Flickr 照片、与 COCO 等已有照片接近的缩略图。这批新图按类别和主体面积分层，分为 85 张训练图、21 张开发图。它们与原 CIFAR-10、CIFAR-10.2、STL-10、COCO、NICO++ 的训练和开发部分一起使用。新训练及开发照片（open_training_photos.csv） · Open Images 官方资料（https://storage.googleapis.com/openimages/web/download_v7.html）

两个起点分别采用原户外权重和上次补训后的户外权重。两种做法均冻结两层卷积以及其他八类分类系数。普通训练更新汽车与卡车分类的权重、偏置和整数缩放系数。难例训练在同样的样本上额外提高容易互相误判的汽车与卡车的分差，例如原两种车的分差绝对值小于等于 6 或已被另一种车判为第一的样本。每组使用相同的正则强度、插值比例和迭代上限，用开发集的整数输出分别选择参数。选定四套权重后才读取 KITTI 的分类成绩。训练程序（train_vehicle_rows.py） · 开发集比较（development.csv） · 四套权重（weights/）

## 复跑

从源码根目录运行。CIFAR-10、STL-10、COCO、CIFAR-10.2 和 NICO++ 路径沿用小主体复验（../image_subject_scale_20261205/README.md）。下面以本机数据目录为例。

```powershell
$study = '03_实验与结果/results/bench/image_vehicle_margin_20261205'
$scales = '03_实验与结果/results/bench/image_subject_scale_20261205'
$contextReport = '03_实验与结果/results/bench/image_context_20261205'
$work = 'E:/codexproject/epv32_vehicle_margin_20261205'
$context = 'E:/codexproject/epv32_context_images_20261205'
$previous = 'E:/codexproject/epv32_subject_scale_20261205'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$coco = 'E:/codexproject/epv32_source_robustness_20261205'
$cifar = 'E:/codexproject/epv32_firmware_inference/cifar10-train.parquet'
$stl = 'E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz'
$valCoco = 'E:/codexproject/epv32_image_20261205/instances_val2017.json'
New-Item -ItemType Directory -Force "$work/sets" | Out-Null
curl.exe -fLsS https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip -o "$work/sets/data_object_label_2.zip"
curl.exe -fLsS https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip -o "$work/sets/devkit_object.zip"
curl.exe -fLsS https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv -o "$work/sets/validation-boxes.csv"
curl.exe -fLsS https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv -o "$work/sets/validation-photos.csv"
$omit = @('03_实验与结果/results/bench/image_resolution_20261205/open_images_manifest.csv',
          '03_实验与结果/results/bench/image_robustness_20261205/open_images_manifest.csv',"$scales/open_full_scene_photos.csv")
$against = @($cifar,"$shift/all_sources.npz","$context/sets/train.npz","$context/sets/test.npz",
             "$previous/sets/full_scene.npz","$previous/sets/open_full_scene.npz")
python -B "$scales/prepare_open_scenes.py" --split validation --labels Car Truck --count 40 --classes "$coco/oid_classes.csv" --boxes "$work/sets/validation-boxes.csv" --metadata "$work/sets/validation-photos.csv" --out "$work/open_train" --omit @omit --coco-metadata "$coco/instances_train2017.json" $valCoco --against @against
python -B "$study/train_vehicle_rows.py" --cifar $cifar --stl $stl --coco-train "$coco/coco_train.npz" --coco-dev "$coco/coco_dev.npz" --shift-train "$shift/cifar102_split_train.npz" --shift-dev "$shift/cifar102_split_dev.npz" --context-train "$context/sets/train.npz" --context-dev "$context/sets/development.npz" --open "$work/open_train/open_full_scene.npz" --out "$work/selected"
python -B "$study/prepare_kitti_vehicles.py" --labels "$work/sets/data_object_label_2.zip" --out "$work/sets" --count 80
python -B "$study/board_vehicle_rows.py" pack --previous "$context/board/board_inputs.npz" --ranges "$contextReport/board_ranges.csv" --coco "$previous/sets/full_scene.npz" --open "$previous/sets/open_full_scene.npz" --road "$work/sets" --out "$work/board"

& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath "$work/board/road.npz" -ImageResults "$work/board/default.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_resolution12_30mhz -ImageTestPath "$work/board/road.npz" -ImageResults "$work/board/original.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_context_30mhz -ImageTestPath "$work/board/road.npz" -ImageResults "$work/board/outdoor.csv"
foreach ($variant in @('retain','outdoor_ordinary','outdoor_hard','retain_ordinary','retain_hard')) {
    $weights = if ($variant -eq 'retain') { "$scales/weights/retain" } else { "$work/selected/$variant" }
    $images = if ($variant -eq 'retain') { 'road' } else { 'combined' }
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $weights -OutputDirectory "$work/firmware/$variant"
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$work/firmware/$variant/shared"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -ImageModelDirectory $weights -OverlayDirectory "$work/firmware/$variant/shared" -ImageTestPath "$work/board/$images.npz" -ImageResults "$work/board/$variant.csv"
}
python -B "$study/board_vehicle_rows.py" summarize --context "$contextReport/board_per_image.zip" --scale "$scales/board_per_image.zip" --captures "$work/board" --road "$work/sets" --kitti-devkit "$work/sets/devkit_object.zip" --out "$work/summary"
```
