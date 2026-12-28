# 道路同框重放与卡车归因

自动入口返回的 `road.selected_box_pixels` 依次为校正照片方向后的原图左、上、宽、高。将这四个数原样交给 `-RoadBox`，会用与自动入口相同的中央正方形坐标取景，再沿用 1.24 倍矩形裁剪、周围画面混合和 12×12 量化。手工指定的框超出中央正方形时，在整张原图内对准该框裁取，周围画面仍用原有中央取景。手工框的置信度 1 表示由用户指定，自动框保留定位器实际置信度。60 张逐图结果（自动框回填逐图.csv） · 整图回退复核（整图回退复核.csv）

正式 Aerial 模型在 60 张原图上逐张通过。每张的 432 个送板输入分量、十分数、预测、道路状态和报车决定一致。旧手工入口取景可显式选择 `-RoadBoxMode Legacy`，在给定 333 个标注框时认对 20 个，夜间 2/225。第 5 天另有独立的 `pixel_training_1p24`，认对 34/333，夜间 10/225。默认 Replay 认对 35/333，夜间 10/225。三种取景各自的命令与成绩（../detail_revision_20261210/README.md#手工给定正确标注框后的车型分对数） · 方图、图边取景和 AeroVision 回填核对（取景边界复核.txt）

## 实板复跑

在解压包根目录运行。`$workspace` 指向存放复现数据和板卡登录文件的工作区。第 107 帧原图来自 BDD100K MOT 的 `b23f7012-fab06dac`，本机保存名为 `0000107.jpg`，帧号从 0 开始。BDD100K 原图与标注说明（https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst） · 第 107 帧来源（https://huggingface.co/datasets/dronefreak/BDD100K-MOT/resolve/main/data/images/track/val/b23f7012-fab06dac/b23f7012-fab06dac-0000108.jpg）

```powershell
$workspace = 'D:/Desktop/全国RISC-V高水平创新及应用大赛-高校赛道'
$data = Join-Path $workspace '03_开发复现/当前复现输入'
$photo = Join-Path $data 'bdd_road_selection/frames/b23f7012-fab06dac/0000107.jpg'
$credential = Join-Path $workspace '04_本机运行/本机配置/board-ssh.xml'
$road = @{
  OverlayDirectory = '03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz'
  HighResolution = $true
  SinglePass = $true
  Timings = $true
  RoadFraming = 'Aerial'
  RoadOutput = 'Located'
  CredentialPath = $credential
}
$auto = & ./02_验证与工具/tools/run_shared_inference.ps1 @road -InputPath $photo
$result = ($auto | Where-Object { $_ -like '{*' } | Select-Object -Last 1) | ConvertFrom-Json
$box = [double[]]$result.road.selected_box_pixels
& ./02_验证与工具/tools/run_shared_inference.ps1 @road -InputPath $photo -RoadBox $box
```

使用同一原图和坐标复算旧手工入口取景。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 @road -InputPath $photo -RoadBox $box -RoadBoxMode Legacy
```

第 107 帧实板自动与同框重放均报汽车，十分数为 `[-28,15,-27,-18,-24,-28,-35,5,-37,-1]`，单遍 34,784 周期。历史取景仍得到猫和“车型未确认”，与此前同一模式的实板记录一致。正式实板配置（实板配置.txt） · 实板自动返回（实板自动选框.txt） · 实板原框重放（实板原框重放.txt） · 实板历史取景（实板历史取景.txt）

## 卡车错在选框还是分类

用正式 12×12 模型的主机整数实现，逐目标比较自动入口、准确重放自动框、准确原图标注框及历史标注取景。选中按既有一对一评分和 IoU ≥ 0.50 统计。逐框表附坐标、十分数和 432 个输入分量。有正确标注后报对的数量用于判断分类，自动道路成绩仍按正式选框评分。归因逐目标（夜间卡车归因逐目标.csv） · 逐来源汇总（卡车归因汇总.csv）

| 材料 | 卡车框 | 无合格候选 | 有合格框但未选中 | 选中但车型判错 | 正确报卡车 | 给准确标注框后报卡车 |
|---|---:|---:|---:|---:|---:|---:|
| MIO 开发 | 54 | 45 | 2 | 5 | 2 | 9 |
| TrafficNight 开发 | 30 | 30 | 0 | 0 | 0 | 0 |
| 六序列夜间 | 14 | 10 | 3 | 1 | 0 | 1 |
| 补充夜间 | 13 | 11 | 2 | 0 | 0 | 0 |

两批夜间样本的 27 个卡车框中，21 个没有合格候选，5 个有候选却未选中。唯一选中的 `b1fbf878-b31a8293` 第 71 帧被判成猫，给准确标注框后判成飞机。`b23f7012-fab06dac` 第 200 帧给准确标注框后可正确报卡车。选框先漏掉了大多数目标，给准确标注后只报对 1/27 也显示现有分类的局限。正式自动继续采用当前模型和单框。

在包的解压根目录运行，沿用页首设置的 `$workspace` 和 `$data`。以下复算另需既有 MIO、TrafficNight 和两批 BDD100K 原图。

```powershell
$checks = '03_实验与结果/results/bench/night_road_next10/day15_release/box_replay_20261210'
$out = Join-Path 'E:/codexproject' ('rv_boxes_' + [guid]::NewGuid().ToString('N'))
python -X utf8 -B "$checks/verify_replay.py" --mio "$data/road_selection_20261207/mio" `
  --traffic "$data/epv32_night_vehicle_20261205/traffic/photos" `
  --bdd "$data/bdd_road_selection/frames" `
  --night "$data/bdd_road_selection_followup/frames" --out $out
```
