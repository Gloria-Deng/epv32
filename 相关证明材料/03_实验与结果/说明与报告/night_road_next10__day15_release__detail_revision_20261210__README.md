# 道路原图框坐标修订

## Detail 原图框

可选 `Detail` 返回校正方向后的原图左、上、宽、高。定位器在中央正方形内用归一化中心和尺寸表示框，修订后先换算两个角，再映射到原图。140 张原图、四种取景共 560 次对照，送板的 432 个输入分量、十分数、预测和道路状态逐项相同。`Detail` 的 48 个有效框坐标全部纠正，越界由 18 个降至 0 个，按 IoU ≥ 0.50 与车辆标注匹配的框由 0 个增至 30 个。这个变化来自返回坐标。修订前后逐图（取景坐标修正前后逐图.csv） · 可选前三框重放（可选三框回填逐对象.csv）

从解压包根目录执行。各节共用以下路径。`$workspace` 指向含外部复现数据的工作区，`$out` 存放本次结果及临时恢复的模型。

```powershell
$workspace = 'D:/Desktop/全国RISC-V高水平创新及应用大赛-高校赛道'
$data = Join-Path $workspace '03_开发复现/当前复现输入'
$out = Join-Path 'E:/codexproject' ('rv_detail_' + [guid]::NewGuid().ToString('N'))
$study = '03_实验与结果/results/bench/night_road_next10/day15_release/detail_revision_20261210'
$traffic = Join-Path $data 'epv32_night_vehicle_20261205/traffic/photos'
$mio = Join-Path $data 'road_selection_20261207/mio'
$bdd = Join-Path $data 'bdd_road_selection/frames'
$night = Join-Path $data 'bdd_road_selection_followup/frames'
```

两张 BDD100K 原图分别来自 `b24ca67a-594d7d3c` 第 79 帧和 `b229488e-e4714bb7` 第 188 帧，帧号从 0 开始。以下使用正式常驻档和工作区已有的板卡登录文件。

```powershell
$photos = @(
  "$bdd/b24ca67a-594d7d3c/0000079.jpg",
  "$night/b229488e-e4714bb7/0000188.jpg"
)
$board = @{
  OverlayDirectory = '03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz'
  HighResolution = $true
  SinglePass = $true
  RoadOutput = 'Located'
  CredentialPath = Join-Path $workspace '04_本机运行/本机配置/board-ssh.xml'
}
& ./02_验证与工具/tools/run_shared_inference.ps1 @board -RoadFraming Detail -InputPath $photos
```

第 79 帧返回框约为 `(280.00, 0.00, 303.64, 539.59)`，分类为马，车型未确认，34,782 周期。第 188 帧为 `(750.74, 358.57, 249.26, 154.92)`，分类为汽车并报车，34,786 周期。两帧的十分数与修订前相同。自动框原样重放的用法是 `Aerial` 自动入口返回坐标，再交给 `-RoadFraming Aerial -RoadBox`。实板原始返回（Detail两张实板原始返回.txt） · Aerial 实板重放命令（../box_replay_20261210/README.md#实板复跑）

## 手工给定正确标注框后的车型分对数

三组使用相同的 241 张原图、333 个正确标注框和正式 12×12 十分类。其中 225 个是 TrafficNight 夜间目标。赛题报告中另有严格紧裁 **20/333、夜间 5/225**，对应原图框直接紧裁实验。333 个逐目标结果（333个手工框三种取景.csv） · 第 5 天取景程序与结果（../../day5_crop_aspect/README.md）

| 取景 | 运行入口与坐标处理 | 合计 | 夜间 |
|---|---|---:|---:|
| Legacy | `-RoadFraming Aerial -RoadBox $box -RoadBoxMode Legacy`。原图宽高归一化，复算旧版手工入口 | 20/333 | 2/225 |
| 第 5 天 1.24 倍 | `review_day5.py` 内的 `pixel_training_1p24`。直接在原图像素坐标中扩展裁剪 | 34/333 | 10/225 |
| Replay | `-RoadFraming Aerial -RoadBox $box -RoadBoxMode Replay`，也可省略模式。用自动取景的中央正方形坐标 | 35/333 | 10/225 |

已有一张原图和按左、上、宽、高排列的 `$box` 时，用上段配置分别运行 Replay 与 Legacy。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 @board -RoadFraming Aerial -InputPath $photo -RoadBox $box -RoadBoxMode Replay
& ./02_验证与工具/tools/run_shared_inference.ps1 @board -RoadFraming Aerial -InputPath $photo -RoadBox $box -RoadBoxMode Legacy
```

三种取景在全部 333 个框上的离线复算命令如下。输出 CSV 同时列出三组，第 5 天组使用原图像素的 `direct_training_view`。MIO 原归档与 TrafficNight 原图在包外。

```powershell
$mioArchive = 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar'
python -X utf8 -B "$study/review_day5.py" --source . --traffic $traffic --mio-tar $mioArchive --out "$out/333个手工框三种取景.csv"
```

Replay 和第 5 天取景有 323/333 个框的 12×12 输入完全相同。MIO `R097` 的原图横向范围是 0 至 720，中央正方形至 600，标注框右边为 585。第 5 天扩边后横向裁剪到 622.08，最高分为飞机 22，汽车为 19。Replay 的扩边裁剪以中央正方形为界，右边为 600，汽车得 28 分、飞机 26 分，这一例使正确数从 34 增至 35。Legacy 的第一名也是飞机。既有训练取景成绩仍按第 5 天的独立命令复算。

## 已选中的 17 个夜间卡车

沿用可选 AeroVision 和指定卡车，按现有一对一 IoU ≥ 0.50 归属。两日共 30 个开发卡车标注，10 月 27 日选中 5/5，11 月 1 日选中 12/25。17 个实际检测框的 IoU 为 0.611 至 0.867。检测框回填逐一复现自动取景，再用同一 Replay 取景换成原图标注框。CSV 保存了两框各自的 432 个输入分量、十分数、第一名、卡车与汽车分数，并用 TrafficNight 原标注多边形随取景和上下文混合估算目标占用的像素面积。等效像素为 144 个位置上目标面积比例之和。逐目标输入与分数（17个卡车及对照样本.csv） · 17 组 12×12 输入（17个卡车检测框与标注框输入.png） · TrafficNight 原始数据说明（https://github.com/AIMSPolyU/TrafficNight）

| 输入框 | 报对卡车 | 汽车分数高于卡车 | 十类第一名为非车辆 | 卡车比分数第一名低的中位数 | 目标轮廓等效像素中位数，满值 144 |
|---|---:|---:|---:|---:|---:|
| 实际检测框 | 0/17 | 5/17 | 16/17 | 38 | 26.08 |
| 准确标注框 | 0/17 | 5/17 | 16/17 | 38 | 22.05 |

换准框令每图有 133 至 329 个输入分量变化。`0121_V.JPG` 的第一名从猫变成鹿，`0299_V.JPG` 从蛙变成马，其余 15 个目标的第一名相同。检测框里至少一半被目标覆盖的像素有 21 至 34 个，标注框里有 17 至 25 个。两种框都包含车体，当前取景下，单独纠正框的几何位置没能纠正任何一个车型。17 个目标中两种框各有 5 个汽车分数更高，16 个第一名落在其他八类，说明优先调整汽车与卡车之间的分数不足以解释这组结果。

对照加入同来源正确选中并分对的两辆汽车。其中一辆在换成标注框后仍报汽车，另一辆变成猫，说明准确标注也会改变本模型依赖的取景。两张背景检测框落在建筑照明和弯道边的路灯照明区域，分别预测为猫和蛙，未计入空帧误报率。BDD 第 200 帧在正式自动入口未定位，给准框后能报卡车，提供了一个可由取景解决的不同案例。上述结果支持继续采用现有正式单框，选中后的识别问题仍需针对新视角与夜间输入确认。对照原图清单（对照样本.csv） · 逐项分数与原图坐标（17个卡车及对照样本.csv）

```powershell
$restore = Join-Path $workspace '03_开发复现/恢复复现数据.py'
python -X utf8 -B $restore --group epv32_oblique_vehicles_20261205 --to "$out/restored"
$model = Join-Path $out 'restored/epv32_oblique_vehicles_20261205/aerovision-full-fp32.onnx'
python -X utf8 -B "$study/compare_truck_crops.py" --traffic $traffic --bdd $bdd --aerial-model $model --out $out
```

## 四种取景与前三框复算

以下命令使用页首定义的路径。几何结果表的正式修订列用于核对本包，旧列用于对照道路同框重放版。

```powershell
$inputs = @('--source', '.', '--six', "$study/六序列", '--ten', "$study/十序列",
  '--mio', $mio, '--traffic', $traffic, '--bdd', $bdd, '--night', $night)
python -X utf8 -B "$study/review_paths.py" @inputs --study geometry --out $out
python -X utf8 -B "$study/review_paths.py" @inputs --study three --out $out
```
