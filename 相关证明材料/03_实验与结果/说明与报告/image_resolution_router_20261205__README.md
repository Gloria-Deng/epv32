# 车载取景分辨率选择与 Windows GPU 实板对照

这次量出两种缩短主机定位时间的方法。第一种从 64×64 缩略图选择一次定位的输入尺寸。第二种保留现有 416×416 原模型，在 Windows GPU 上执行定位。两种方法都把取景后的 32×32 图像送入 PYNQ-Z2，每张运行一次 12×12 分类。FPGA 主频为实测 30.303 MHz。此前实板工程及定位对照（../image_vehicle_latency_20261205/README.md）

## 独立图源

继续使用 292 张 BDD100K、329 张 A2D2、107 张 IRUVD 和 93 张新视频组 BDD100K 小车辆照片。另从 MIO-TCD 的人工标注中选取 156 张此前未使用的固定摄像头照片，汽车和重型卡车各 78 张。每类按主体占普通画面面积分段。0.6% 到 4.5%、4.5% 到 12% 和 12% 以上各 26 张。轻型皮卡属于原数据集的独立类别，选图时作为邻近车辆处理。用普通取景和主体框图像排除高度相似的照片。原图只用于本地复验。照片编号及主体面积（mio_photos.csv） · MIO-TCD 作者资料、标注与许可（https://tcd.miovision.com/challenge/dataset.html）

## 缩略图选择器

对 BDD100K 训练组 1,040 张照片分别生成普通取景及 224、288、352、416 四种定位取景。以板端的整数分类参考程序计算正确与否，并用正确类别与最高错误类别的分数差提供额外训练信号。用归一化亮度、颜色及横竖边缘等缩略图统计预测各方法相对固定 416 的收益，再计入定位成本。比较线性回归及两个不同训练起点的小模型，两起点均训练 90 轮。只用同源且视频组分开的 240 张开发图确定模型及设置。开发集选择器认对 132 张，固定 416 认对 129 张。独立图源另用随机重新分配作对照。随机对照在每个图源中采用相同的各尺寸数量。取景训练和设置（policy.csv） · 开发集比较（development.csv） · 按图像选分辨率的原研究（https://papers.nips.cc/paper_files/paper/2021/hash/e56954b4f6347e897f954495eab16a88-Abstract.html）

| 图源 | 图片 | 普通取景 | 固定 416 | 缩略图选择 | 同比例随机分配 |
|---|---:|---:|---:|---:|---:|
| BDD100K | 292 | 144 | 166 | 150 | 151 |
| A2D2 | 329 | 52 | 106 | 88 | 86 |
| IRUVD | 107 | 19 | 67 | 58 | 57 |
| BDD100K 新小车辆 | 93 | 50 | 57 | 52 | 50 |
| MIO-TCD 固定摄像头 | 156 | 15 | 23 | 21 | 19 |
| 合计 | 977 | 280 | 419 | 369 | 363 |

缩略图选择在五批图中使用 416 共 127 次，直接普通取景 268 次。它比同样分配比例的随机组多认出 6 张，比固定 416 少认出 50 张。原 A2D2 卡车由固定 416 的 82 张降到 64 张，说明开发集的设置在其他拍摄条件下少用了必要的高分辨率。正式入口采用固定 416 定位。逐来源、各类别及周期（selector_by_source.csv）

## Windows GPU 对照

用 ONNX Runtime 的 DirectML 在本机适配器 1 执行原 416 定位模型。977 张输入都进行了实板复测。16 张的 12×12 整数输入发生变化，其中 15 张的十类分数发生变化。每张最终类别、卷积周期和整网周期与 CPU 定位所得结果逐项相同。第二层为 29,579 周期。GPU 与 CPU 逐图比较（directml_per_photo.csv） · 各图源比较（directml_by_source.csv） · DirectML 官方使用说明（https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html）

直接裁取的 `Tight` 模式另复测四批共 884 张。CPU 认对 475 张，GPU 认对 476 张。23 张的分类分数有变化，其中一张 A2D2 汽车从误判变为正确，整网多用 2 周期。所有图片的第二层均为 29,579 周期。直接裁取按来源对照（directml_tight_by_source.csv） · 逐图实板输出（board_per_image.zip）

五个图源各选 8 张。从照片读取开始，按 CPU、GPU、GPU、CPU 顺序各运行两次取景和板上分类。80 个配对的中位数从 25.23 降到 22.12 ms，第 95 百分位从 72.88 降到 66.84 ms，70 个配对更快。每次先用同一张照片预热，表内时间从正常入口开始读取单张照片计算。适配器编号随电脑变化。测试时用运行记录确认定位由 DirectML 图执行。逐请求用时（host_gpu_timing.csv） · 分图源用时（host_gpu_by_source.csv）

| 图源 | 次数 | CPU 中位数 | GPU 中位数 |
|---|---:|---:|---:|
| BDD100K | 16 | 25.00 ms | 21.87 ms |
| A2D2 | 16 | 71.80 ms | 65.78 ms |
| IRUVD | 16 | 34.47 ms | 30.84 ms |
| BDD100K 新小车辆 | 16 | 22.07 ms | 18.95 ms |
| MIO-TCD | 16 | 16.89 ms | 15.33 ms |

## 固定摄像头的误判

自动定位时有 72 张图实际裁取，其中 29 张保留的主车框面积不足八成。用人工标注替换自动框后，156 张里有 31 张认对，比自动框多 8 张。78 辆卡车仍只有 2 张认对，换用人工框直接裁取后为 3 张。自动框直接裁取时，25 张卡车被判为汽车。人工框纠正了部分汽车误判，固定摄像头视角的卡车还需要分类权重适应。人工框和自动框四种取景结果（mio_framing_comparison.csv） · 逐张车框覆盖率和识别结果（mio_framing_per_photo.csv） · 逐图实板输出（board_per_image.zip）

## 运行

常规照片入口仍用 CPU 定位，可从源码根目录或独立解压目录打开原始 JPEG 或 PNG。已有 DirectML 环境时显式选用对应编号。以下第一个命令使用 CPU，第二个命令使用本机已验收的适配器 1。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Context -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Context -RoadLocatorDevice 1 -InputPath $photo
```

本机验证用的 DirectML 安装在 E 盘独立目录，原 Python 的 CPU 推理库保留原版本。在其他环境复跑时，可按需建立独立运行目录。以下命令只在该段调用内使用新的推理库。

```powershell
$directml = 'E:/codexproject/epv32_vehicle_resolution_router_20261205/directml'
python -m pip install --no-cache-dir --target $directml --no-deps onnxruntime-directml==1.24.4
$priorPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $directml
    & ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Context -RoadLocatorDevice 1 -InputPath $photo
} finally {
    $env:PYTHONPATH = $priorPath
}
```

## 解压目录验收

从独立解压目录以 CPU、GPU 两种方式各打开五个图源的原图。保留场景外圈时，每张的分数、类别和周期均与对应的整批结果一致。两张直接裁取的原图也走通两种设备，其类别和周期相同，其中一张的一类分数相差 1。普通入口依次提交鹿图、短语音和同一张鹿图，返回 `deer`、`yes`、`deer`。两次鹿图分数和 33,712 个周期相同。包内 140 份 FPGA 配置和推理固件逐字节沿用上一版，AutoTile 现有 29 项检查通过。独立目录实板结果（unpacked_board.csv）

从该解压目录重跑原 38 分 49 秒混噪录音。总命中 68 / 192，混噪部分 28 / 96，两类误触发为 6 次和 0 次。9,313 窗的 111,756 个分类分数及每次触发决定逐项符合电脑复算，也与上一版实板结果相同。混噪复测统计（original_mixed_result.csv） · 逐窗实板输出（original_mixed_capture.zip）

## 实验复跑

开发复跑时，先用上一轮的定位脚本生成四种尺寸的浮点模型并备好各来源的照片清单。以下命令从源码根目录执行。MIO-TCD 作者的原归档约 3.74 GB，照片解出到 E 盘。

```powershell
$study = '03_实验与结果/results/bench/image_resolution_router_20261205'
$work = 'E:/codexproject/epv32_vehicle_resolution_router_20261205'
$prior = 'E:/codexproject/epv32_vehicle_locator_20261205'
$latency = 'E:/codexproject/epv32_vehicle_latency_20261205'
$weights = '03_实验与结果/results/bench/image_domain_train_20261205/weights/small_ordinary'
New-Item -ItemType Directory -Force $work | Out-Null
python -B "$study/prepare_route_data.py" --sets "$prior/sets" --models "$latency/models" --classifier $weights --out "$work/data" training.csv development.csv
python -B "$study/fit_resolution_choice.py" --data "$work/data" --out "$work/policy"
# 原始数据位于 G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar
python -B "$study/prepare_fixed_camera.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar' --out "$work/mio"
$lists = @("$prior/sets/bdd_held.csv","$prior/sets/a2d2.csv","$prior/sets/iruvd.csv","$latency/sets/fresh_bdd.csv","$work/mio/mio_fixed.csv")
python -B "$study/prepare_route_board.py" --models "$latency/models" --policy "$work/policy" --out "$work/replay" @lists
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$work/replay/board_inputs.npz" -ImageResults "$work/replay/selector.csv"
python -B "$study/summarize_route_board.py" "$work/replay" --capture "$work/replay/selector.csv"
```
