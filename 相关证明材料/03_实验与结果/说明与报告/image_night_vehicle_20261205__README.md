# 夜景车辆定位、暗光对照和实板复验

通过已知车框测量分类器，再用相同照片测量自动选车。所有分类均由 PYNQ-Z2 上的自研 RV32IM 核在 30.303 MHz 下运行一次 12×12 整数推理。选车和取景在电脑上运行。

## 数据与同图对照

从作者发布的 TrafficNight 可见光图片按时间间隔至少 24 秒取 274 张。训练、开发和最终评测按整个拍摄日期分开，分别有 138、74、225 个车辆框。一张图可能包含两种车辆，每张最多保留一辆汽车和一辆明确标为 Trucks 的卡车。还有从 UAVDT 五段官方夜间测试录像取出的 93 个车辆框，其中 3 辆卡车，每辆只取一帧。伊拉克原图中补了 51 个夜间车辆框，其中 9 个卡车框，取样排除先前用过的原图。伊拉克和 TrafficNight 的图片标注没有可用的逐车编号，按车辆框计数。 TrafficNight 作者资料（https://github.com/AIMSPolyU/TrafficNight） · UAVDT 作者资料（https://sites.google.com/view/daweidu/projects/uavdt） · 伊拉克原图与标注（https://zenodo.org/records/7401615）

另取 VisDrone 环岛、高架两处的 39 个日间目标。同一原图和车框分别使用原曝光和乘以 0.45 的曝光。用原卡车权重时，给定框的卡车由 10 / 10 到 4 / 10，汽车由 18 / 29 到 25 / 29。卡车在位置和画面保持一致的情况下也会因亮度变化判错。 配对结果（paired_changes.csv）

在 74 个夜景开发输入上，参考 DEDet 的分阶段曝光处理，分别试了定位前提亮、取景后的亮度曲线和局部对比度。原卡车权重自动取景认对 4 / 30 辆卡车。定位前提亮仍是 4，取景后用两种提亮方式均为 0。直接给车框时，三种曝光处理的分类收益也没有稳定覆盖两类车辆。 曝光开发对照（curves.csv） · 曝光校正研究（https://rgu-repository.worktribe.com/output/2204926）

## 真实夜景训练

以航拍权重和此前的卡车权重为起点，各训练两个设置。共用 713 张日间航拍训练图、相同的地面训练图、训练次数和整数校准图，校准图包含训练日期的夜景。两组补充输入各有 95 个汽车框、43 个卡车框。对照组使用原日间图按 0.45 压暗，实验组使用 TrafficNight 的两个训练日期中的真实夜图。两个起点均从另外两个开发日期选择迭代次数和权重插值比例，再将选定版本与原权重送上板。 训练与开发选择（training_choices.csv） · 两起点各轮结果（training_development.csv）

| 三批独立夜景，已知车框 | 原卡车权重 | 卡车起点加真实夜景 | 正确数变化 |
| --- | ---: | ---: | ---: |
| TrafficNight，225 个框 | 87 / 225 | 115 / 225 | +28 |
| 伊拉克，51 个框 | 26 / 51 | 34 / 51 | +8 |
| UAVDT，93 个框 | 60 / 93 | 57 / 93 | −3 |
| 三批卡车，104 个框 | 47 / 104 | 67 / 104 | +20 |
| 三批汽车，265 个框 | 126 / 265 | 139 / 265 | +13 |
| 合计，369 个框 | 173 / 369 | 206 / 369 | +33 |

采用卡车起点的版本作为按需选择的夜景权重。按正确车框计算，卡车提高 19.23 个百分点，汽车提高 4.91 个百分点。UAVDT 的卡车由 2 到 3 张，汽车由 58 到 54 张。与同一起点的人工压暗对照相比，真实夜景在三批已知框上由 158 到 206 个，共多认对 48 个。航拍起点从人工压暗改为真实夜景，合计从 158 到 192 个，其中汽车多认对 66 个、卡车少认对 32 个。 按来源、机位与类型的实板结果（board_summary.csv）

### 自动选车的区分

原卡车权重用自动取景时，369 个框里 25 个同时选中目标中心并认对车型。换夜景权重后是 24 个。104 个卡车框在原自动定位下都没有选中中心，其中 9 个是原图中央的主要车辆，其余为画面里的指定车辆。真实夜景补训合入已知车框的可选运行命令。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -RoadBox $left,$top,$width,$height -RoadBoxMode Legacy `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz -InputPath $photo
```

四个数是校正照片方向后的左、上、宽、高像素。批量测试可用同一固件目录指定 `-HighResolution -SinglePass -ImageTestPath $images -ImageResults $result`。

自动选车入口可将 AeroVision 作者发布的 `aerovision-full-fp32.onnx` 路径传给 `-AerialVisDroneModel`。该模型在电脑上用 640×640 输入确定车辆位置，RISC-V 核仍用同一套夜景权重完成分类。 AeroVision 作者发布页（https://github.com/puneetpal-singh/aerovision-lab/releases/tag/onnx-fp32-v0.1）

| 固定夜景权重，车框命中且车型正确 | 现用 416 定位 | AeroVision 640 |
| --- | ---: | ---: |
| TrafficNight | 4 / 225 | 44 / 225 |
| 伊拉克 | 2 / 51 | 20 / 51 |
| UAVDT | 18 / 93 | 38 / 93 |
| 三批卡车 | 0 / 104 | 13 / 104 |
| 合计 | 24 / 369 | 102 / 369 |

相较同权重的现用定位，车框命中由 32 到 186 / 369，同时认对车型净增 78 个。TrafficNight 卡车增加 8 个，伊拉克增加 5 个，UAVDT 的 3 个卡车仍需改进。两次定位都在相同原图上比较。对 273 张不同原图，从解码后到取景完成的电脑端中位用时从 38.421 到 99.586 ms。另对 54 张原图走完整命令入口，首张单列，其余的单张往返中位用时分别是 37.015 和 97.703 ms。两个入口都只在板上执行一次推理。 逐来源定位与分类（locator/board_summary.csv） · 原图往返时间（raw_latency.csv）

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -AerialVisDroneModel $onnx `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz -InputPath $photo
```

## 复跑

```powershell
$here = '03_实验与结果/results/bench/image_night_vehicle_20261205'
$work = 'E:/codexproject/epv32_night_vehicle_20261205'
$uavdt = 'E:/codexproject/epv32_aerial_vehicle_20261205'
$prior = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$tracks = 'E:/codexproject/epv32_oblique_track_20261205'
$start = '03_实验与结果/results/bench/image_oblique_vehicle_20261205/weights/small_ordinary_plain_extra_side'
python -B "$here/traffic_night.py" "$work/traffic"
python -B "$here/night_holdout.py" --original $uavdt --previous $prior --visdrone $tracks --out "$work/cross_camera"
python -B "$here/night_views.py" --traffic "$work/traffic" --holdout "$work/cross_camera" --model $start --out "$work/views"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz `
  -ImageTestPath "$work/views/held/inputs.npz" -ImageResults "$work/night_truck_real.csv"
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput `
  -ImageHighBundle "$here/weights/night_truck" -OutputDirectory "$work/rebuilt"
```

配对训练用 `fit_night_vehicle.py`，分别把 `image_aerial_vehicle_20261205/weights/small_ordinary_plain` 下的航拍权重和上述卡车权重传给两个 `--start`。地面训练及 CIFAR 划分沿用航拍权重的复现路径（../image_aerial_vehicle_20261205/README.md）。按每套固件跑 `night_board_report.py` 汇总逐图结果。拷到独立目录时，用 `-CredentialPath` 引用原板卡登录文件。 逐图实板结果（board_outputs.zip）

定位对照调用 `night_locator.py --root "$work/traffic" "$work/cross_camera" --model $onnx --out "$work/location"`。用夜景固件批量执行其 `inputs.npz`，再把逐图输出和同目录的 `order.csv` 传给 `night_board_report.py`。 定位实板逐图结果（locator/board_outputs.zip）

## 独立解压验收

夜景固件从独立解压目录重建，八个输出与包内逐字节相同，AutoTile 现有 29 项检查通过。给同一张原图指定车框，旧卡车权重判为汽车，夜景权重判为卡车。用新自动选车入口交替提交伊拉克原图、短语音、TrafficNight 原图，返回卡车、`yes`、卡车。四次夜景图片推理的分数和周期与批量实板输出逐项相同。 独立重建（unpacked_rebuild.csv） · 原图与短语音交替提交（unpacked_switch.csv）

原 38 分 49 秒录音用正式设置重播，总命中 68 / 192、混噪段 28 / 96、两类误触发 6 次和 0 次。9,313 个窗的 111,756 个分数和每窗触发决定，与上一工程包的实板结果及电脑整数复算逐项相同。 混噪复验（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
