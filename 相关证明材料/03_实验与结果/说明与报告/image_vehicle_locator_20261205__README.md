# 车载照片自动取景实板对照

12×12 车载档权重固定，每张照片在 PYNQ-Z2 只做一次十类整数推理。普通取景、按纹理取景、轻量定位和公开定位器都只决定送入芯片的 32×32 RGB 图像。取景用原始照片，标注框只用于训练和比较。应用仍由自研 RV32IM 核给出十类分类结果。机内测量频率为 30.303 MHz。

## 在同一批照片上的实板结果

拍摄方向固定时，上一轮从原车框裁图能显著提高识别。本次研究自动找车。YOLOX-Nano 只取车辆框和定位置信分。其公开模型原先在 COCO 训练，未用以下三批道路实测图片。PYNQ-Z2 仍执行车载档模型的一次推理，每条结果与电脑整数计算比较。上一轮同框对照（../image_balanced_training_20261205/README.md） · YOLOX 作者及公开模型（https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md）

| 图源 | 样本数 | 普通取景 | 固定中心 | 按纹理 | 轻量中心版 | 轻量候选框版 | 公开定位直接裁取 | 公开定位保留外圈 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BDD100K | 292 | 144 | 121 | 134 | 142 | 143 | 174 | 166 |
| 其中卡车 | 112 | 59 | 45 | 55 | 57 | 59 | 48 | 65 |
| A2D2 | 329 | 52 | 41 | 56 | 54 | 52 | 194 | 106 |
| 其中卡车 | 136 | 41 | 35 | 42 | 41 | 41 | 54 | 82 |
| IRUVD | 107 | 19 | 20 | 34 | 21 | 19 | 84 | 67 |
| 其中卡车 | 31 | 13 | 11 | 20 | 14 | 13 | 26 | 23 |

只用自动定位的裁图，BDD100K 从 85 张汽车、59 张卡车变为 126 张汽车、48 张卡车。22 张原先认对的卡车被改错，12 张仍保留至少八成主车框。保留原场景外圈后，BDD100K 的汽车和卡车分别为 101 和 65 张。A2D2 分别为 24 和 82 张，IRUVD 分别为 44 和 23 张。三批图合计从 215 到 339 张，净增 124 张，准确率提高 17.03 个百分点。三种取景均只运行一遍原 12×12 网络，第二层逐张为 29,579 周期，整网约 50,175 周期，约 1.656 ms。实板汇总（board_by_source.csv） · 逐图实板输出（board_per_image.zip）

在同一台 Windows i9-14900HX 上各取 12 张 BDD100K 和 A2D2 图，交替运行普通取景、OpenCV 定位、四线程 ONNX Runtime 定位。保留外圈时，从电脑读取单张文件到板上返回结果，BDD100K 的中位数为 18.25、67.40、37.33 ms，A2D2 为 82.71、135.06、103.87 ms。再用提速后的定位器复测美德两批 621 张图的两种取景。保留外圈的分类逐图一致，直接裁取的 A2D2 少认对 1 张。片上周期统计不含解码、定位与传输。单张文件往返计时（host_paired_engines.csv） · 提速后实板结果（onnxruntime_board.csv） · ONNX Runtime 线程说明（https://onnxruntime.ai/docs/performance/tune-performance/threading.html）

## 轻量取景对照

车载图沿用 1,040 张训练和 240 张开发图片，按原视频前缀隔开。将普通中心方形从原图缩成 64×64，三个卷积层在 16×16 网格上预测目标。中心版学习主车辆中心、偏移和大小，约 90.1 万次乘加。候选框版在同一网格预测三种取景宽度对主车框的覆盖，约 89.7 万次乘加。每种方法从两个训练起点训练 24 轮，以开发集选择轮次、取景大小和置信分。中心版使用 12,515 字节 NumPy 权重，候选框版 12,480 字节。电脑上的轻量推理输出与训练库输出核对一致。训练实现（train_locator.py） · 中心版开发设置（point_development.csv） · 候选框版开发设置（anchor_development.csv） · CenterNet 参考（https://arxiv.org/abs/1904.07850）

中心版在 BDD100K 开发集从 116 到 121 张，240 张中实际裁取 36 张，汽车增加 6 张、卡车少 1 张。候选框版在开发集只触发一次，正确数从 116 降至 115 张。中心版在 IRUVD 仅裁取 3 张，改对 2 张。以两地 24 张照片在 PYNQ-Z2 的 ARM 上计时，完成解码后，普通取景和中心版的中位数分别为 135.61 和 234.03 ms。两种轻量定位器作为训练对照保留。板上 ARM 逐张计时（arm_preparation.csv）

## 数据和取景

BDD100K 的 292 张图使用此前评估的官方验证帧。图像从伯克利官方归档按需读取，复跑得出原车载档正确数。A2D2 沿用 18 段德国道路录像的 329 张图。IRUVD 从作者发布的印度道路验证部分取出 107 张图，其中汽车 76 张、卡车 31 张。只采用汽车和卡车为主要框的照片，用原文件名的数值序号拉开间隔，排除高度相似的普通取景与主体裁图。三来源均未参与取景的训练和设置选择。BDD100K 作者资料（https://github.com/bdd100k/bdd100k） · A2D2 作者资料（https://a2d2-dataset.github.io/） · IRUVD 照片编号（iruvd_photos.csv） · IRUVD 作者资料（https://github.com/IRUVD/IRUVD）

对公开定位器，先将同一中心方形缩成 416×416，再按车辆置信分及面积选择一个框。开发集选定置信分 0.45、裁取边长为预测车框最长边的 1.35 倍。框信心不足时保留普通取景。保留背景的版本把车框范围缩到中心 26×26，外侧使用原场景缩略图，在相接的两像素过渡。两种方法均使用同样的定位器、同样的框与设置。未将公开定位器给出的汽车或卡车类别用作十类推理结果。公开模型取景程序（reference_locator.py） · 同框混合和单张照片入口（vehicle_locator.py）

## 解压目录实板验收

从 E 盘的独立解压目录为两种取景各提交三地原始照片。六次单遍推理的十类分数、预测和周期全部与批量结果相同。再用常规入口提交鹿图、短 WAV、鹿图，依次返回 `deer`、`yes`、`deer`。两次鹿图的分数相同，均为 33,712 周期。新工程包的 140 份板卡配置和推理固件与上一工程包逐字节相同。AutoTile 的 29 项已有用例通过。独立目录实板输出（unpacked_board.csv）

从同一解压目录以正式语音设置重跑原 38 分 49 秒混噪录音。总命中 68 / 192，混噪部分 28 / 96，无目标段误触发 6 次，含目标词段额外触发 0 次。9,313 个窗口的 111,756 个分类分数及其触发决定逐项符合电脑定点复算，并与上一工程包相同。板上处理耗时 104.760 秒。命中和误触发统计（original_mixed_result.csv） · 混噪逐窗实板输出（original_mixed_capture.zip）

## 复跑

在源码根目录或解压目录使用照片入口。装有 `onnxruntime` 的 Python 用于运行随包的 YOLOX-Nano 模型。该文件来自 Megvii 发布的 0.1.1rc0。 模型发布（https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0） · Apache 2.0 许可（YOLOX-LICENSE.txt）

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Context -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Tight -InputPath $photo
```

下面的整批复跑沿用此前训练和评估的本机目录。训练另需 PyTorch，原图按需下载到 E 盘。

```powershell
$study = '03_实验与结果/results/bench/image_vehicle_locator_20261205'
$work = 'E:/codexproject/epv32_vehicle_locator_20261205'
$bdd = 'E:/codexproject/epv32_domain_train_20261205/sets'
$road = 'E:/codexproject/epv32_road_views_20261205'
$audi = 'E:/codexproject/epv32_balanced_training_20261205/a2d2'
$classifier = '03_实验与结果/results/bench/image_domain_train_20261205/weights/small_ordinary'
New-Item -ItemType Directory -Force $work | Out-Null
python -B "$study/prepare_locator.py" bdd_train --in-dir $bdd --out "$work/sets"
python -B "$study/prepare_locator.py" bdd_held --in-dir $bdd --bdd-meta "$road/bdd-samples.json" --out "$work/sets"
python -B "$study/prepare_locator.py" a2d2 --in-dir $audi --out "$work/sets"
python -B "$study/prepare_locator.py" iruvd --in-dir $work --out "$work/sets"
python -B "$study/train_locator.py" --sets "$work/sets" --out "$work/model"
python -B "$study/train_locator.py" --anchors --sets "$work/sets" --out "$work/anchor_model"
curl.exe -fLsS https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx -o "$work/yolox_nano.onnx"

foreach ($method in @('point','anchor','yolox','yolox_context')) {
    $trial = "$work/${method}_full"
    $bundle = if ($method -eq 'point') { "$work/model/weights.npz" } elseif ($method -eq 'anchor') { "$work/anchor_model/weights.npz" } else { "$work/yolox_nano.onnx" }
    $detector = if ($method.StartsWith('yolox')) { @('--yolox','--onnxruntime') } else { @() }
    $context = if ($method -eq 'yolox_context') { @('--context') } else { @() }
    python -B "$study/evaluate_locator.py" select --sets "$work/sets" --out $trial --model $bundle --classifier $classifier @detector @context
    python -B "$study/evaluate_locator.py" pack --sets "$work/sets" --out $trial --model $bundle --subsets bdd_held a2d2 iruvd @detector
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$trial/board_input.npz" -ImageResults "$trial/board.csv"
    python -B "$study/evaluate_locator.py" summarize --sets "$work/sets" --out $trial --model $bundle --capture "$trial/board.csv"
}
```

用一张普通照片独立复跑取景和识别。将 `$photo` 换成图片的完整路径，外圈保留原场景时加 `--interior 26`。

```powershell
python -B "$study/vehicle_locator.py" $photo --yolox --onnxruntime --model "$work/yolox_nano.onnx" --scale 1.35 --minimum-confidence .45 --out "$work/vehicle.png"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -InputPath "$work/vehicle.png"
```
