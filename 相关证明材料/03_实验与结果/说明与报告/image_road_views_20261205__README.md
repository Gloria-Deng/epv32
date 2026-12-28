# 固定相机与航拍道路照片的取景复验

## PYNQ-Z2 实板结果

在 FishEye8K 和 VisDrone 上共取 400 张新图，包含 324 张汽车、76 张卡车。五套权重各执行 1,600 次单遍推理，全部类别分数与电脑整数计算逐张一致。按普通取景计算，两套车辆重训在三个子集的总正确数都高于原户外权重。汽车贡献了大部分增量。卡车从原户外权重的 2 / 76 分别到 4 / 76 和 3 / 76。逐来源、类别与周期（board_by_source.csv） · 分相机及来源片段结果（board_by_camera.csv） · 逐图实板输出（board_per_image.zip）

| 普通取景 | 图片数 | 赛用 10×10 单遍 | 原户外 12×12 | 道路重训 | 较平衡的车辆重训 |
|---|---:|---:|---:|---:|---:|
| FishEye8K 固定相机 | 105 | 0 | 13 | 19 | 18 |
| VisDrone 测试开发 | 111 | 4 | 3 | 5 | 5 |
| VisDrone 验证 | 184 | 4 | 5 | 11 | 10 |
| 合计 | 400 | 8 | 21 | 35 | 33 |

| 同一批 400 张图 | 普通 | 固定放大 | 自动取景 | 标注框放大 |
|---|---:|---:|---:|---:|
| 赛用 10×10 单遍 | 8 | 5 | 14 | 39 |
| 原户外 12×12 | 21 | 2 | 15 | 33 |
| 道路重训 | 35 | 8 | 27 | 53 |
| 较平衡的车辆重训 | 33 | 6 | 26 | 62 |

固定放大保留至少 80% 车辆框的有 85 张，自动取景为 152 张。两种取景都可能漏掉靠边的小车。带标注框的放大输入显著提高了正确数，从道路重训的 35 到 53，从较平衡重训的 33 到 62。即使已知车框，最好的结果仍只有 15.50%，说明这批照片还有俯视角度、鱼眼变形和场景变化带来的分类困难。自动取景的试验代码可从原目录复跑，赛用入口采用普通取景。逐图保留比例与分类（per_photo.csv）

同一套 12×12 固件在 30.303 MHz 维持每张约 50,177 周期，第二层仍为 29,579 周期。不同取景都提交相同尺寸的输入，只更换像素。电脑端实测，自动取景相对普通取景在三批图增加 1.66–2.91 ms 的预处理时间中位数，时间从解码完成后的 RGB 图像开始计。预处理用时（processing_time.csv）

## 车载图复验

另取 233 张 BDD100K 车载图片，其中汽车 137 张、卡车 96 张。按道路类型、时段和类别抽取，抽取范围内有 228 个不同的片段编号前缀。沿用同一组权重、固定放大与自动取景参数。每套权重在 PYNQ-Z2 完成 932 个输入，分数逐图符合电脑整数计算。位置标注用于选图和诊断取景。BDD100K 官方资料（https://github.com/bdd100k/bdd100k） · 带标注图片的下载镜像（https://huggingface.co/datasets/Hanshiya/bdd100k） · 车载逐图对照（dashcam/per_photo.csv）

| BDD100K，233 张 | 普通取景 | 其中卡车，96 张 | 固定放大 | 自动取景 | 标注框放大 |
|---|---:|---:|---:|---:|---:|
| 赛用 10×10 单遍 | 22 | 20 | 26 | 23 | 61 |
| 原户外 12×12 | 48 | 33 | 37 | 47 | 75 |
| 道路重训 | 55 | 37 | 53 | 59 | 88 |
| 较平衡的车辆重训 | 58 | 39 | 52 | 61 | 96 |

较平衡的车辆重训相对原户外 12×12，在相同取景下多认对 10 张，提高 4.29 个百分点。卡车多 6 张，分别来自白天高速、白天住宅区、黄昏或清晨高速、黄昏或清晨城市道路。白天城市道路少 1 张，另外三组持平。将它用于自动取景时，整体多认对 3 张，卡车从 39 张降至 37 张，电脑端预处理的增量中位数为 1.65 ms。原户外与较平衡重训的普通图分别平均 50,175.51 和 50,175.40 周期。按道路类型及时间逐组比较（dashcam/board_by_camera.csv） · 每种取景的板内周期（dashcam/board_by_source.csv） · 逐图实板输出（dashcam/board_per_image.zip）

在同一台 PYNQ-Z2 上用相同内核补测此前的 CIFAR-10.2 车辆优先权重。该权重此前在 CIFAR-10.2 认对 985 / 2,000。本轮普通取景，在固定相机和航拍中认对 16 / 400，其中卡车 8 / 76。在 BDD100K 中认对 28 / 233，其中卡车 21 / 96。目前各套权重的收益仍随拍摄方式变化。CIFAR-10.2 原实板结果（../image_cifar102_adaptation_20261205/README.md）

## 实验方法

四种输入来自同一张照片。普通入口使用中心方形。固定放大只保留该方形中间的一部分。自动取景先将普通方形缩到 48×48，计算原图和模糊图的颜色差，限制少数极亮边缘的影响，再搜索能集中较多细节的方形窗口。中心距离参与评分。使用原车框的放大图作为诊断对照。普通、固定放大、自动取景三个输入在裁剪时均只读图片。每张图都由原 FPGA 固件推理一次，仍输出原十类。自动取景（road_crop.py） · 输入准备（prepare_road_views.py）

旧 KITTI 的 210 张图用于选定取景参数。用两个原有 12×12 权重检查汽车和卡车，以四项中最差的识别率变化与平均变化之和选择设置。新图评估分别复用赛用 10×10 单遍、原户外 12×12、上次道路重训和上次较平衡的车辆重训，另补测 CIFAR-10.2 车辆优先权重。五套都是此前已训练的权重。开发图选取程序（select_crop.py） · 取景设置比较（development.csv） · 选定设置（selection.csv）

固定相机照片来自 FishEye8K 的官方测试部分，航拍照片来自 VisDrone 的测试开发及验证部分。选普通取景中至少保留 80% 主体框、可见面积至少占 0.8%、且另一种车辆可见面积低于主体一半的图。按相机或来源片段限量，并留出帧间距。比较缩略全图以及单独的车辆区域，仅两者都高度相似才排除。FishEye8K 把轿车、SUV 和厢式轻型车归在汽车，VisDrone 将厢式车单独标注。逐图记录保留原标签映射。图号、相机与主体框保留比例（photos.csv） · FishEye8K 作者资料（https://github.com/MoyoG/FishEye8K） · FishEye8K 图像下载镜像（https://huggingface.co/datasets/Voxel51/fisheye8k） · VisDrone 作者资料（https://github.com/VisDrone/VisDrone-Dataset）

## 复跑

从源码根目录运行。VisDrone 档案取自 Ultralytics 公开仓库，按官方目录读取。以下命令沿用原工作目录的 KITTI 准备文件，使用源码库里的权重重新构建固件。

```powershell
$study = '03_实验与结果/results/bench/image_road_views_20261205'
$work = 'E:/codexproject/epv32_road_views_20261205'
$previous = 'E:/codexproject/epv32_vehicle_margin_20261205'
New-Item -ItemType Directory -Path $work -Force | Out-Null
curl.exe -fLsS https://huggingface.co/datasets/Voxel51/fisheye8k/resolve/main/samples.json -o "$work/fisheye-samples.json"
# 原始数据位于 G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-test-dev.zip
# 原始数据位于 G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-val.zip
curl.exe -fLsS https://huggingface.co/datasets/Hanshiya/bdd100k/resolve/main/samples.json -o "$work/bdd-samples.json"
python -B "$study/select_crop.py" --kitti "$previous/sets/kitti_full.npz" --out "$work/selection"
python -B "$study/prepare_road_views.py" --fisheye "$work/fisheye-samples.json" --drone 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-test-dev.zip' --drone-validation 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-val.zip' --selection "$work/selection/selection.csv" --out "$work/expanded"
python -B "$study/prepare_road_views.py" --dashcam "$work/bdd-samples.json" --selection "$work/selection/selection.csv" --out "$work/dashcam"
$variants = [ordered]@{
    road_trained = '03_实验与结果/results/bench/image_vehicle_margin_20261205/weights/outdoor_ordinary'
    road_retained = '03_实验与结果/results/bench/image_vehicle_margin_20261205/weights/retain_ordinary'
    cifar102 = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
}
foreach ($variant in $variants.Keys) {
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $variants[$variant] -OutputDirectory "$work/firmware/$variant"
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$work/firmware/$variant/shared"
}
foreach ($set in @('expanded','dashcam')) {
    $inputPath = "$work/$set/road.npz"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -ImageTestPath $inputPath -ImageResults "$work/$set/default.csv"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_context_30mhz -ImageTestPath $inputPath -ImageResults "$work/$set/outdoor.csv"
    foreach ($variant in $variants.Keys) {
        & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory "$work/firmware/$variant/shared" -ImageModelDirectory $variants[$variant] -ImageTestPath $inputPath -ImageResults "$work/$set/$variant.csv"
    }
    python -B "$study/summarize_road_views.py" --board "$work/$set" --out "$work/${set}_summary" --models default outdoor road_trained road_retained cifar102
}
```
