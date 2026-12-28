# 航拍指定车辆与第二层卷积

在 PYNQ-Z2 以 30.303 MHz 验证。电脑对原图取景，自研 RV32IM 核每次完成一遍 12×12 整数分类。

## 六个独立录像机位

使用 VisDrone MOT 官方 test-dev 原图和逐车编号，选 138 辆车，每辆只评一张，含 37 辆卡车、101 辆汽车。每个机位每类最多取 18 辆，优先选择该车成为中心主要目标的帧。62 辆是中心主要目标，其余为包含指定车辆的照片。根据代表帧中的视角把夜间路口、环岛和高架三处列为侧向组，共 62 辆，其中 15 辆卡车。对照 VisDrone 静态训练和开发清单，剔除了另一个侧向机位 `uav0000201`。 VisDrone 作者的官方划分（https://github.com/VisDrone/VisDrone-Dataset#task-4-multi-object-tracking） · 原始测试归档镜像（https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/tree/main）

| 机位 | 卡车数 | 航拍权重自动取景·指定车框 | 卡车权重自动取景·指定车框 |
| --- | ---: | ---: | ---: |
| 夜间路口 `uav0000120` | 5 | 0 / 5 · 1 / 5 | 0 / 5 · 1 / 5 |
| 环岛 `uav0000355` | 5 | 4 / 5 · 5 / 5 | 2 / 5 · 5 / 5 |
| 高架 `uav0000370` | 5 | 5 / 5 · 5 / 5 | 4 / 5 · 5 / 5 |
| 侧向机位合计 | 15 | 9 / 15 · 11 / 15 | 6 / 15 · 11 / 15 |

用卡车权重时，给定正确位置使侧向两类总体由 36 增至 47 / 62，准确率提高 17.74 个百分点。要求同时选中车框中心并认对车型，侧向卡车由 3 到 11 / 15。6 辆自动认对的卡车中，3 辆取景中心落在别处。夜间路口在标注框内仍有 4 辆卡车判错。使用常规航拍权重时，六个机位整组的指定框结果由 90 到 87 / 138。使用卡车补训权重时由 88 到 97 / 138，逐车改对 23 辆、改错 14 辆。 逐机位结果（board_by_camera.csv） · 逐车结果（board_per_vehicle.csv）

夜间 5 辆卡车按指定框取景后，用航拍权重有 3 辆判成汽车、1 辆判成狗。32×32 输入图的亮度均值取中位数，夜间路口约为 74 / 255，日间环岛和高架为 140 和 145 / 255。拍摄位置、车辆和亮度在这些样本间同时变化。

## 自动取景对照

在 UAVDT 的 79 段开发片段上比较三个相邻帧设置。用中帧前后各 4 帧支持已有框，也试用两侧匹配的框补中帧缺失。另比较单张照片中对偏离中心或尺寸较小的目标追加一次内圈定位。探讨邻帧匹配时参考了 ByteTrack 对弱检测框的利用方式。实验代码复用同一个检测器，车辆类型由板上网络判断。 ByteTrack 作者实现（https://github.com/ifzhang/ByteTrack） · 取景开发结果（development.csv）

六个独立机位使用航拍权重时，三帧取景从 90 到 90 / 138，内圈再定位从 90 到 89。卡车权重在这两种取景下分别从 88 到 91、从 88 到 91；侧向卡车分别从 6 到 7、从 6 到 6。三帧取景只多认出环岛的 1 辆侧向卡车。电脑从图片解码后到取景完成的中位用时依次为 34.877、104.518、59.507 ms，顺序为原取景、三帧取景、内圈再定位。默认仍用单张原取景。 独立机位对照（board_by_camera.csv）

指定车框已加入正常入口。四个数字依次为照片校正方向后的左、上、宽、高像素，取景保留长宽比例和周围画面。一条命令内的图片都使用同一坐标，语音仍走普通短语音入口。已有框时直接取景，省去电脑定位。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -RoadBox 633,60,119,111 -RoadBoxMode Legacy `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_aerial_truck_30mhz -InputPath $photo
```

## 固定权重的第二层卷积

在 12×12 网络的 3 行 2 列输出块内，让卷积核先向下移动，再换列。按输入首次使用顺序读取，内核一个时刻最多同时保留的输入字由 10 个降到 8 个，乘积数和模型参数相同。RTL 仿真测得每遍仍读 6,336 个权重字、3,456 个激活字，另有 8 次非激活的标量读取被消除。 生成代码（../../../../02_验证与工具/tools/autotile/codegen.py） · RTL 读取计数（conv2_reads.txt）

| 实板配置 | 同权重输入数 | 第二层周期 | 每张整网节省 |
| --- | ---: | ---: | ---: |
| 航拍 | 933 | 28,521 → 28,381 | 140 周期 |
| 道路 | 4,365 | 28,521 → 28,381 | 140 周期 |
| 航拍卡车 | 5,163 | 28,521 → 28,381 | 140 周期 |

10,461 次推理的十类整数分数逐项相同，三个档位各保留原 FPGA 配置，常驻固件均少 36 字节。140 周期在当前主频相当于每张省 4.62 微秒。航拍档整网均值从 49,078.32 到 48,938.32 周期，含板内处理，电脑取景时间单独计算。 实板周期（conv2_board.csv）

10×10 的同样遍历方式在 21,469 张上每张整网平均增加 42.58 周期，因此 10×10 继续采用已有顺序。重新测了早一版 `release_30mhz`，与现在正常入口的 10×10 均衡档对照，官方 10,000 张均认对 6,140 张，每遍第二层从 16,385 到 15,789，含镜像后平均每张省 980.25 周期。这次旧固件重测与之前的配对结果使用了不同的两套常驻程序。 同图分数和周期（board_outputs.zip）

## 复跑

```powershell
$here = '03_实验与结果/results/bench/image_oblique_tracks_20261205'
$work = 'E:/codexproject/epv32_oblique_track_20261205'
$prior = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$uavdt = 'E:/codexproject/epv32_aerial_vehicle_20261205'
python -B "$here/mot_source.py" "$work/vismot"
python -B "$here/prepare_tracks.py" --mot "$work/vismot" --uavdt $uavdt --dev "$prior/uavdt_dev" --out "$work/tracks"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_aerial_vehicle_30mhz `
  -ImageTestPath "$work/tracks/visdrone/inputs.npz" -ImageResults "$work/tracks/aerial.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_aerial_truck_30mhz `
  -ImageTestPath "$work/tracks/visdrone/inputs.npz" -ImageResults "$work/tracks/truck.csv"
python -B "$here/summarize_tracks.py" --tracks "$work/tracks" --out "$work/report"
```

原 UAVDT 开发图按上一次复现命令（../image_oblique_vehicle_20261205/README.md）生成。完整逐图对照另外收入原图输入顺序、取景后的图像数组及实板输出，图片原件从数据集按帧号读取。从外部目录上板时，用 `-CredentialPath` 指定已有的板卡登录文件。

## 独立工程目录验收

赛用 10×10 均衡固件和新卡车 12×12 固件从独立解压目录重建，每套八个文件与包内逐字节一致。从正常入口提交夜间原图，自动取景判为汽车。指定同一张图中的卡车位置，交替提交原图、短语音和原图，依次得到卡车、`yes`、卡车。另用环岛和高架原图验证指定车框，两张均认作卡车。五次图片推理的分类分数和周期均与批量实板输出一致。 独立重建（unpacked_rebuild.csv） · 原图和语音交替结果（unpacked_switch.csv）

用正式语音设置重播原 38 分 49 秒录音，总命中 68 / 192，混噪段 28 / 96，两类误触发为 6 次和 0 次。9,313 个窗的 111,756 个分类分数和各窗触发决定，与原实板结果及电脑复算逐项一致。AutoTile 现有 29 项检查全部通过。 混噪统计（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
