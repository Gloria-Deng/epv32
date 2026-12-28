# 同一套 12×12 权重的小图与车载图对照

## PYNQ-Z2 实板结果

四套配对权重和一套整数偏置校正版分别处理同一批 27,041 张图，其中 A2D2 的 329 张图首次用于评估。分类分数逐张与电脑整数计算一致。五套权重中，CIFAR-10.2 最多认对 977 张，距赛用 10×10 的 984 张差 7 张。车载起点受约束版在 BDD100K 多认对 2 张，在 A2D2 少认对 17 张。赛用档仍采用 10×10，独立车载用途继续用已交付的 12×12 档。全部来源和周期（board_by_source.csv） · 各类结果（board_by_class.csv） · 逐图实板输出（board_per_image.zip）

| 图源 | 数量 | 赛用 10×10 | 原小图起点 | 已交付车载档 | 小图普通 | 小图受约束 | 车载普通 | 车载受约束 | 偏置校正 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 10,000 | 6,140 | 5,975 | 5,772 | 5,910 | 5,882 | 5,874 | 5,817 | 5,855 |
| CIFAR-10.2 | 2,000 | 984 | 985 | 936 | 972 | 977 | 967 | 971 | 945 |
| STL-10 | 7,200 | 3,609 | 3,846 | 3,596 | 3,748 | 3,715 | 3,730 | 3,624 | 3,710 |
| NICO++ 户外 | 1,268 | 175 | 185 | 263 | 212 | 216 | 220 | 215 | 198 |
| BDD100K 原独立批次 | 292 | 40 | 44 | 144 | 132 | 132 | 124 | 146 | 128 |
| A2D2 新道路照片 | 329 | 15 | 12 | 52 | 29 | 31 | 31 | 35 | 31 |

与同起点普通训练相比，受约束训练在 CIFAR-10.2 的两组净增分别为 5 和 4 张。在 BDD100K 的两组净增为 0 和 22 张，后者有 30 张改对、8 张改错。其中汽车由 62 增至 87 张，卡车由 62 降至 59 张。已交付车载档在 A2D2 的 193 张汽车和 136 张卡车中，分别认对 11 张和 41 张。新车载受约束版分别认对 4 张和 31 张，18 段录像中 10 段退步、8 段持平。同起点改对改错（board_by_method.csv） · 按录像（a2d2_by_sequence.csv） · 按主体面积（a2d2_by_size.csv）

整数偏置在开发集选出后，正式 CIFAR-10.2 相对同一权重少认对 22 张。BDD100K 同一权重多认对 4 张，其中卡车增加 9 张、汽车减少 5 张。A2D2 总正确数仍为 31 张。五套新权重共用实测 30.303 MHz 的 FPGA 配置，第二层逐张均为 29,579 周期，整网平均落在 50,175.65 到 50,175.98 周期之间，约 1.656 ms。第 95 百分位都是 50,180 周期。常驻固件为 22,552 字节，静态占用为 29,668 字节，可用栈为 18,972 字节。相同原权重每张省 1,370 周期的内核改动已单独验收。固定权重的第二层卷积实板结果（../image_context_20261205/README.md）

## 上一轮错判变化

从 CIFAR-10.2 车辆优先权重换成已交付的可选车载档，2,000 张官方图有 118 张由错变对、167 张由对变错。原先认对的卡车被改判为汽车、狗被改判为猫，各 21 张。这 167 张图在原权重中的第一名领先分数中位数为 4。改判统计只用于确定需要研究的问题。训练和选设置沿用原来的训练集、开发集，采用训练集上两套模型给出不同判断或分差较小的图片。逐来源变化（old_training_changes.csv） · 原来认对的图改判为何类（old_training_lost_by_class.csv）

## 同结构训练与整数偏置

分别由 CIFAR-10.2 车辆优先权重、已交付车载权重出发。普通和受约束的训练用相同样本、镜像选择、归一化统计和学习率，各训练四轮。每批分别计算 CIFAR-10.2、BDD100K 的损失对参数的导数。在受约束的训练中，如果 AdamW 的拟议更新会在一阶近似下增大其中任一项损失，就把更新投影到同时满足两项条件的方向。推理仍使用两层卷积和原四区整数分类器。训练代码（train_balanced.py） · A-GEM 研究（https://arxiv.org/abs/1812.00420）

两次受约束训练分别修正了 538 和 516 个拟议更新，每次共 720 批。对应车载损失方向的冲突分别有 501 和 499 批，对应小图损失方向的分别有 41 和 22 批。修正以后的最大正向投影长度小于 5×10⁻⁸，该量按各批导数的长度归一化。训练更新统计（updates.csv）

训练后在开发集中比较五个起点的整数偏置校正结果，逐个调整现有的十类偏置。每个偏置在原整数输出的约 ±5 分内搜索。全程使用与板上相同的整数乘法、舍入和饱和。卷积权重、分类权重、输入尺寸和指令数沿用起点。最终选中车载起点的普通训练权重，其 CIFAR-10.2 开发集从 967 / 2,000 到 980 / 2,000，BDD100K 开发集从 112 / 240 到 116 / 240。整数偏置选参代码（calibrate_bias.py） · 训练配对（selected.csv） · 整数偏置选参（calibration_selected.csv）

## 独立车载图片

从 Audi A2D2 官方数据的 18 段录像中等距选择 2,016 个前向相机标注帧。使用原始标注中的二维框确定主车辆。普通取景保留至少 80% 主体框，可见面积至少占画面 0.8%，其他种类车辆的可见框小于主体的一半。对每段录像的同类车辆限制数量并拉开所选帧的间隔，再比较缩略图去掉高度相似的画面。保留 329 张正常取景图，其中汽车 193 张、卡车 136 张，覆盖全部 18 段录像。汽车、卡车的可见主体框面积中位数分别为 3.40% 和 3.84%。它们独立留作实板评估。工程中记录原图编号、原标注位置和推理输出。原图编号（a2d2_photos.csv） · 取图程序（prepare_a2d2.py） · A2D2 官方说明（https://a2d2-dataset.github.io/） · 原数据目录（https://registry.opendata.aws/aev-a2d2/）

### 同一辆车的取景与图像细节

将同一批照片分别用普通取景、取普通 32×32 缩略图的一部分放大、用原图取完全相同的范围重新缩小。裁取方框边长取主体框最长边的 1.45 倍并限制在普通取景范围内。后两列的取景相同，输入尺寸和板上权重一致。从原图裁取保留了缩略图已经丢失的细节。每套完整复测 987 个输入，普通图的分类分数及分层周期与单独评估一致。逐辆车对照（detail_per_photo.csv） · 按类别、面积与录像统计（detail_by_group.csv） · 生成和统计代码（a2d2_detail.py）

| 档位及类别 | 图片数 | 普通取景 | 缩略图放大 | 原图同框裁取 |
|---|---:|---:|---:|---:|
| 赛用 10×10 | 329 | 15 | 71 | 110 |
| 其中汽车 | 193 | 1 | 49 | 64 |
| 其中卡车 | 136 | 14 | 22 | 46 |
| 已交付车载档 | 329 | 52 | 129 | 178 |
| 其中汽车 | 193 | 11 | 100 | 125 |
| 其中卡车 | 136 | 41 | 29 | 53 |

12×12 车载档从缩略图放大改用原图同框裁取，53 张改对、4 张改错，净增 49 张。卡车单用缩略图放大净少 12 张，从原图同框裁取再净增 24 张。普通取景在 329 张中将 159 张判成飞机或船，其中 78 张是卡车。训练后在普通取景中的误判仍多。裁取使用 A2D2 人工标注框，以上对照用于定位问题，赛用照片入口仍采用普通取景。本工程此前在 KITTI 的取景与背景对照（../image_vehicle_margin_20261205/README.md） · 猫狗下采样与更换背景的对照（../image_conv2_20261205/README.md）

## 复跑

从源码根目录执行。训练集和开发集沿用前一轮的工作目录。新 A2D2 数据由原始公开记录下载，输出留在本机工作目录。上一轮数据准备（../image_domain_train_20261205/README.md）

```powershell
$study = '03_实验与结果/results/bench/image_balanced_training_20261205'
$work = 'E:/codexproject/epv32_balanced_training_20261205'
$previous = 'E:/codexproject/epv32_domain_train_20261205'
$context = 'E:/codexproject/epv32_context_images_20261205'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$coco = 'E:/codexproject/epv32_source_robustness_20261205'
$train = @(
    '--cifar','E:/codexproject/epv32_firmware_inference/cifar10-train.parquet',
    '--stl','E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz',
    '--shift-train',"$shift/cifar102_split_train.npz", '--shift-dev',"$shift/cifar102_split_dev.npz",
    '--context-train',"$context/sets/train.npz", '--context-dev',"$context/sets/development.npz",
    '--coco-train',"$coco/coco_train.npz", '--coco-dev',"$coco/coco_dev.npz",
    '--bdd',"$previous/sets", '--out',"$work/weights"
)
python -B "$study/board_balanced.py" diagnose --previous "$previous/board" --out "$work/diagnosis"
python -B "$study/prepare_a2d2.py" --out "$work/a2d2"
python -B "$study/train_balanced.py" @train --epochs 4 --threads 7
python -B "$study/calibrate_bias.py" @train
python -B "$study/board_balanced.py" pack --previous "$previous/board" --a2d2 "$work/a2d2/a2d2.npz" --out "$work/board"

$test = "$work/a2d2/a2d2.npz"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $test -ImageResults "$work/board/a2d2_official.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath $test -ImageResults "$work/board/a2d2_dashcam.csv"
$small = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $small -OutputDirectory "$work/firmware/small_base"
Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$work/firmware/small_base/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory "$work/firmware/small_base/shared" -ImageModelDirectory $small -ImageTestPath $test -ImageResults "$work/board/a2d2_small_base.csv"
foreach ($name in @('small_ordinary','small_projected','road_ordinary','road_projected','calibrated')) {
    $bundle = "$work/weights/$name"
    $firmware = "$work/firmware/$name"
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $bundle -OutputDirectory $firmware
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$firmware/shared"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory "$firmware/shared" -ImageModelDirectory $bundle -ImageTestPath "$work/board/combined.npz" -ImageResults "$work/board/$name.csv"
}
python -B "$study/board_balanced.py" summarize --previous "$previous/board" --board "$work/board" --manifest "$work/a2d2/a2d2_photos.csv" --out "$work/summary"

python -B "$study/a2d2_detail.py" prepare --a2d2 "$work/a2d2" --out "$work/detail"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath "$work/detail/paired.npz" -ImageResults "$work/detail/official.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$work/detail/paired.npz" -ImageResults "$work/detail/dashcam.csv"
python -B "$study/a2d2_detail.py" summarize --a2d2 "$work/a2d2" --out "$work/detail" --capture "$work/detail/official.csv" "$work/detail/dashcam.csv"
```
