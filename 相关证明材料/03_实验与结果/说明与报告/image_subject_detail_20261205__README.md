# 保留车辆比例的取景对照

取景和分类分别运行。主机用现有 416×416 定位器找一辆车，PYNQ-Z2 的 RV32IM 核用同一份 12×12 INT8 权重分类。矩形取景从原始照片读取主体区域，横竖方向使用同一缩放比例。以车辆长边确定裁切范围，按实际比例决定插入区域的短边，并在边缘两像素过渡到原场景。

## 开发图与验收图

- 继续使用 AAU 两个开发路口的 90 张图和 BDD100K 的 240 张开发图。在同一权重下比较两种方形、两种矩形裁切和现有直接裁切，各尝试四种车框长边上限。以 AAU 总正确率为主，兼顾 BDD100K 总正确数及车辆两类正确数。选中的是长边留到检测框的 1.40 倍、最小裁切长边为中心画面 10% 的矩形，沿用 0.45 定位置信分。AAU 开发正确数 16→22，BDD100K 129→133。 全部开发对照（development.csv） · 选定设置（selected.csv）
- 新验收使用 FishEye8K 官方训练部分中本工程此前未用过的 13 台相机。此前版本只用过作者划为测试的 camera1、camera2、camera4 和 camera7。鱼眼原图在两种取景下送入完全相同的板端程序。按相机与类别限量，同一原片段至少间隔 12 帧，同一画面选择主体明显的汽车或卡车。作者标签将部分厢式轻型车归入汽车。 作者仓库与划分（https://github.com/MoyoG/FishEye8K） · 原图镜像（https://huggingface.co/datasets/Voxel51/fisheye8k） · 等比例取景参考（https://leotac.github.io/pdfs/tits2022viewpoint.pdf）
- 上一轮用过的 AAU 五个路口、Tallinn 和四批车载图用于复查，保持图片、权重与入口一致。AAU、Tallinn 和 FishEye8K 另用同一人工框试两种输入，将局部区域直接保留原图细节，或先降为长边 6 像素再放回同一个区域。相同的裁切位置、比例以及框外画面使两者可以比较主体空间细节的影响。

## 实板结果

| 来源 | 总正确张数 | 汽车正确张数 | 卡车正确张数 |
|---|---:|---:|---:|
| FishEye8K，13 台新相机 | 72→77 / 186 | 68→73 / 146 | 4→4 / 40 |
| AAU，五个复查路口 | 73→80 / 182 | 66→72 / 128 | 7→8 / 54 |
| Tallinn，复查照片 | 24→31 / 65 | 15→26 / 45 | 9→5 / 20 |
| A2D2，复查照片 | 106→114 / 329 | 24→30 / 193 | 82→84 / 136 |
| BDD100K，原复查批 | 166→165 / 292 | 101→105 / 180 | 65→60 / 112 |
| BDD100K，小车复查批 | 57→52 / 93 | 50→45 / 80 | 7→7 / 13 |
| IRUVD，复查照片 | 67→66 / 107 | 44→47 / 76 | 23→19 / 31 |

新鱼眼相机改对 10 张、改错 5 张，净增的 5 张全为汽车。原四批车载照片合计 396→397 张，收益随来源变化。普通入口、保留外圈和直接裁取原有命令继续使用原配置。矩形取景在固定摄像头任务中作为可选运行方式。3,374 次实板推理每张均只运行一遍，第二层始终为 29,579 周期，整网约 50,175 周期。按相机、图源和类别实测（board_by_camera.csv） · 逐图分类差异（board_by_photo.csv） · 实板分数与周期记录（board_captures.zip）

原图仍有可用的车身细节。新鱼眼图中，汽车框的短边中位数为 154.5 个原图像素，卡车为 196 个，进入普通 12×12 后几何投影仅约 1.54 和 1.67 个输入像素。采用原自动取景后约 1.74 和 1.78 个像素。矩形取景应用到 71 张，其中 17 辆卡车，其他照片定位置信分未达到 0.45。用人工框固定裁切时，保留原图细节比先降为长边 6 像素多认对 30 张，其中汽车多认对 31 张，卡车少 1 张。AAU 与 Tallinn 的同框对照分别多认对 28、14 张。这里衡量的是主体细节，图片只有整车框标注。 原图与输入像素估计（subject_pixels.csv） · 新鱼眼照片清单（fisheye_photos.csv）

原图标注框的长短边比在不同拍摄来源出现反转。AAU 汽车与卡车的中位数为 1.15、1.33，FishEye8K 为 1.50、1.30，Tallinn 为 1.99、1.81。只按形状比例区分汽车和卡车会随来源偏向不同类别。 原图车框尺寸（subject_pixels.csv）

## 正常入口

在源码根目录或解压目录运行。矩形取景使用 CPU 定位，装有 DirectML 时可选择本机对应显卡。十类分数仍由板上 RISC-V 核计算。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Detail -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Detail -RoadLocatorDevice 1 -InputPath $photo
```

## 独立解压目录验收

从三个固定摄像头来源各取 8 张原图，以保留场景、矩形、矩形、保留场景的顺序运行，预热后的 96 次结果均与对应的实板批量分数、类别、推理次数和周期一致。48 个配对的读图到返回中位数为 41.62 和 44.05 ms，逐对增加量的中位数为 0.97 ms。矩形模式在 14 个配对更快。 正常入口逐图计时（unpacked_cpu_timing.csv）

用本机 DirectML 适配器 1 依次提交鱼眼原图、短语音、Tallinn 原图和同一张鱼眼图。两张照片的分数、类别和周期与 CPU 批量结果一致，短语音返回 `yes`。包内 140 份现用 FPGA 配置与推理固件和上一版逐字节相同，AutoTile 的现有 29 项检查通过。 GPU 与混合输入实板结果（unpacked_gpu_detail.csv）

从解压目录重跑原 38 分 49 秒混噪录音。总命中 68 / 192，混噪部分 28 / 96，两类误触发为 6 次和 0 次。9,313 窗的 111,756 个分类分数、触发决定和芯片周期均与上一版实板结果逐项一致。 混噪复测统计（unpacked_original_mix.csv） · 逐窗实板输出（unpacked_original_mix.zip）

## 复跑

从源码根目录执行。AAU 和 Tallinn 原图使用上一轮数据准备方式（../image_fixed_vehicle_20261205/README.md），BDD100K 原图和清单使用车载定位对照（../image_vehicle_locator_20261205/README.md）。

```powershell
$study = '03_实验与结果/results/bench/image_subject_detail_20261205'
$work = 'E:/codexproject/epv32_subject_detail_20261205'
$fixed = 'E:/codexproject/epv32_fixed_vehicle_20261205'
$road = 'E:/codexproject/epv32_vehicle_locator_20261205/sets'
New-Item -ItemType Directory -Force $work | Out-Null
curl.exe -fLsS 'https://huggingface.co/datasets/Voxel51/fisheye8k/resolve/main/samples.json' -o "$work/fisheye-samples.json"
python -B "$study/prepare_fisheye.py" --metadata "$work/fisheye-samples.json" --out "$work/fish"
python -B "$study/prepare_detail_views.py" --out "$work/development" "AAU=$fixed/aau/development.csv" "BDD=$road/development.csv"
python -B "$study/select_detail.py" fit --data "$work/development" --out "$work/policy"
python -B "$study/prepare_detail_views.py" --marked --out "$work/fisheye" "FishEye=$work/fish/new_cameras.csv"
python -B "$study/select_detail.py" stage --data "$work/fisheye" --policy "$work/policy/selected.csv" --out "$work/board"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$work/board/inputs.npz" -ImageResults "$work/board/board.csv"
python -B "$study/summarize_detail.py" --data "$work/board" --capture "$work/board/board.csv" --out "$work/results"
```
