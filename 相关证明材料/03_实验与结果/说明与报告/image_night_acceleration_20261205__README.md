# 夜景定位的电脑端提速

夜景原图用 AeroVision 采集车辆候选位置。原来的 `-RoadLocatorDevice` 现在也能作用于这个定位模型。选择 DirectML 时，把动态 ONNX 的输入尺寸固定为 1 张、3 个颜色通道、640×640。这样运行库可以在创建会话时准备固定尺寸的计算。输入转换直接把字节图像写入连续浮点数组。自研 RV32IM 核仍完成 12×12 整数分类。

```powershell
$onnx = 'E:/codexproject/epv32_oblique_vehicles_20261205/aerovision-full-fp32.onnx'
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -AerialVisDroneModel $onnx `
  -RoadLocatorDevice 1 -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz -InputPath $photo
```

适配器编号随电脑配置变化，本机实测使用编号 1。运行命令使用支持 DirectML 的 ONNX Runtime。定位模型可从原作者的发布页取得。 DirectML 使用说明（https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html） · AeroVision 发布页（https://github.com/puneetpal-singh/aerovision-lab/releases/tag/onnx-fp32-v0.1）

## 同图实板复验

使用 523 张原始照片、624 个标注车辆框。内容包括 TrafficNight 的 225 个框、伊拉克的 51 个框、UAVDT 的 93 个框、DroneVehicle 的 216 个框和 VisDrone 日间的 39 个框。用同一份 ONNX、相同输入尺寸和同一套 12×12 夜景分类权重，在 PYNQ-Z2 上比较 CPU 与 DirectML。

624 个框的最终类别、是否选中标注目标和板内周期均逐项相同。617 个框的十类整数分数完全相同。另 38 个框的取景小图有像素差异，每个颜色通道最大相差 1 个灰度级，其中 7 个框的分数有差异。三批夜景的 369 个框中，选中目标且分类正确均为 102 个，包含 13 个卡车。第二层卷积每遍为 28,381 周期，整网平均 48,936.48 周期。 各来源实板数据（board_summary.csv） · 逐框变化（per_vehicle.csv）

三批夜景的 369 个 CPU 取景输入与上一工程包逐图相同，本次实板回放的全部分类分数和周期与上次 CPU 结果吻合。

| 523 张图，电脑端阶段 | CPU 中位用时 | DirectML 中位用时 |
| --- | ---: | ---: |
| ONNX 定位推理 | 22.471 ms | 10.123 ms |
| 定位含输入准备和选框 | 27.528 ms | 15.857 ms |
| 解码、定位和取景合计 | 32.649 ms | 21.066 ms |

同一运行库、同一批文件交替调用两种定位方式。计时使用已预热的会话，原图解码单独计时。会话初始化约 165 和 573 ms。前期 18 张同图测试中，选择编号 1 并固定尺寸后，定位比该适配器的动态尺寸用时更短。 分阶段实测（prepare_timing.csv） · 会话测量（sessions.csv）

从 18 个拍摄组中取 54 张原始照片，按 CPU、DirectML、DirectML、CPU 顺序走实际命令。每次首张单列，余下 106 个配对中有 97 个更快，配对节省时间的中位数为 7.875 ms。单张从读取原图到返回分类的中位用时由 43.910 到 35.354 ms，第 95 百分位由 73.435 到 67.682 ms。两端都使用 ONNX Runtime 1.24.4。该对照独立于前一轮的 97.703 ms 测量。 往返时间（raw_summary.csv） · 逐文件时间和分类（raw_timing.csv）

## 剩余选车问题

单独核对定位器给出的全部有效车框。UAVDT 的 3 个夜间卡车标注均能找到置信度达到 0.20 且中心命中的候选框，最终选择均落到别处。TrafficNight 的 92 个卡车框中，73 个有够置信度的对应候选，最终选中 19 个。现阶段的损失集中在同一张照片出现多辆车时如何确定要分类的目标。 逐录像候选框对照（candidate_summary.csv） · 各目标的候选与选中情况（box_candidates.csv）

## 复跑

```powershell
$study = '03_实验与结果/results/bench/image_night_acceleration_20261205'
$work = 'E:/codexproject/epv32_night_acceleration_20261205'
$night = 'E:/codexproject/epv32_night_vehicle_20261205'
$previous = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$onnx = "$previous/aerovision-full-fp32.onnx"

# 已有支持 DirectML 的 Python 时可直接使用。下两行演示独立的依赖目录。
$directml = "$work/directml"
python -m pip install --target $directml --no-deps onnxruntime-directml==1.24.4
$env:PYTHONPATH = $directml

python -B "$study/compare_runtime.py" --night $night --previous $previous --model $onnx --device 1 --out "$work/paired"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz `
  -ImageTestPath "$work/paired/inputs.npz" -ImageResults "$work/paired/board.csv"
python -B "$study/aerial_runtime_report.py" --paired "$work/paired" --out "$work/summary"
```

夜景和 DroneVehicle 原图沿用夜景研究的准备命令（../image_night_vehicle_20261205/README.md）和侧向航拍原图准备（../image_oblique_vehicle_20261205/README.md）。若从工程以外的解压目录接板，指定已有的 `-CredentialPath`。

## 独立目录验收

从独立解压目录重建夜景固件，八个输出逐字节相同，AutoTile 的 29 项检查通过。通过带 DirectML 的正常入口依次提交伊拉克原图、短语音、TrafficNight 原图及同一张伊拉克原图，返回卡车、`yes`、卡车、卡车。三次图像输出的分类分数及周期均与批量实板结果相同。 重建结果（unpacked_rebuild.csv） · 实际交替提交（unpacked_switch.csv） · 批量实板数据（same_photo_board.zip）

用正式语音设置重播原 38 分 49 秒混噪录音，总命中 68 / 192，混噪段 28 / 96，两类误触发为 6 次和 0 次。9,313 个窗的 111,756 个分类分数及每窗触发决定，与前一工程包的实板数据和电脑整数复算逐项相同。 混噪统计（unpacked_original_mix.csv） · 逐窗输出（unpacked_original_mix.zip）
