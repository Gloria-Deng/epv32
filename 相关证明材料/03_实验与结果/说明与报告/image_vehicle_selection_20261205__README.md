# 多辆车同框时的车型优先选取

从同一次 AeroVision 定位取得的候选框中，优先选出用户指定的汽车或卡车。电脑参考候选框的置信度、位置和面积；自研 RV32IM 核用原夜景权重进行一次 12×12 整数分类。结果保留板端的十类分数和车型。只有定位候选达到所选车型要求，且板上判断为该车型时，`target_confirmed` 才为真。

```powershell
$onnx = 'E:/codexproject/epv32_oblique_vehicles_20261205/aerovision-full-fp32.onnx'
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -AerialVisDroneModel $onnx `
  -AerialTarget Truck -RoadLocatorDevice 1 `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz -InputPath $photo
```

找汽车时使用 `-AerialTarget Car`。平常自动取景可以省略 `-AerialTarget`。当候选里没有满足所选车型条件的框时，仍按普通优先级取景并返回分类。GPU 适配器编号随电脑配置变化。 定位权重作者发布页（https://github.com/puneetpal-singh/aerovision-lab/releases/tag/onnx-fp32-v0.1）

## 开发和独立原图

开发阶段用 TrafficNight 开发日期、原 UAVDT 侧向开发录像和 DroneVehicle 验证图，共 232 张原图、262 个框。沿用公开研究中的候选框排序思路，在相同候选框上比较普通顺序、提高中心权重和限定车型证据。指定模式使用车型分数至少 0.12、达到同框最高车型分数的四分之一，并且原有框置信度达到 0.20 的候选。参数在开发对照后固定，各种取景仍在同一次定位输出上完成。 开发对照（development.csv） · 候选框排序研究（https://openaccess.thecvf.com/content_ICCV_2019/html/Tan_Learning_to_Rank_Proposals_for_Object_Detection_ICCV_2019_paper.html）

新增 109 个标注框。VisDrone MOT 取三个未用于本工程检测训练、开发和前次轮次评估的机位，汽车、卡车分别为 65 和 6 个，每个跟踪编号只取一帧。UAV-OBB 取 31 个汽车框和 7 个卡车框，来自 Ahmad 等作者以 CC BY 4.0 发布的验证和测试图片。按原始帧编号间隔取样，转动的车框由四个标注角点转换到取景坐标。另复测上次用过的 624 个框。 VisDrone 作者划分（https://github.com/VisDrone/VisDrone-Dataset） · UAV-OBB 作者数据及许可（https://data.mendeley.com/datasets/6snrjwcpkh/4）

| 场景 | 车型 | 自动选中且认对 | 指定车型后选中且认对 |
| --- | --- | ---: | ---: |
| 新 VisDrone MOT 机位 | 汽车 | 27 / 65 | 28 / 65 |
| 新 VisDrone MOT 机位 | 卡车 | 0 / 6 | 1 / 6 |
| 新 UAV-OBB 原图 | 汽车 | 20 / 31 | 20 / 31 |
| 新 UAV-OBB 原图 | 卡车 | 2 / 7 | 3 / 7 |
| 上次三批夜景 | 卡车 | 13 / 104 | 27 / 104 |

前次自动漏选的三辆 UAVDT 夜间卡车，按车型选择后选中两辆，其中一辆的板上判断正确。将无类别的选择规则换为开发集选出的另一方案时，109 个新框里的汽车正确数由 47 降到 46，卡车由 2 到 3。普通自动选车采用原有规则，明确要找的车型用指定模式。三组取景上板均只执行一次分类，第二层为 28,381 周期。 各机位实板结果（board_by_camera.csv） · 逐车框实板对照（board_per_vehicle.csv）

按原图去重，66 张有汽车且没有可见标注卡车的图中，36 张的板端类别为卡车，12 张的确认结果为真。只计确认结果时，本轮指定模式在 109 个新框上仍选对并认对 4 辆卡车和 48 辆汽车，在三批旧夜景上为 26 / 104 辆卡车。 逐框输出与车型确认（board_per_vehicle.csv）

三辆 UAVDT 夜间卡车另做逐车核对。M0203 的候选框覆盖了标注车框的 91.7%，板上已认对。M0205 有 12 个中心命中的有效车辆候选，卡车分数最高为 0.002，因此定位器对这些框缺少卡车证据。M1001 已选中目标，候选框覆盖标注面积的 71.5%，板上判成汽车；给定原标注框后，同一权重认对。 三辆夜间卡车的候选与实板结果（uavdt_remaining.csv）

## 复跑

```powershell
$here = '03_实验与结果/results/bench/image_vehicle_selection_20261205'
$work = 'E:/codexproject/epv32_vehicle_selection_20261205'
$night = 'E:/codexproject/epv32_night_vehicle_20261205'
$previous = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$tracks = 'E:/codexproject/epv32_oblique_track_20261205'
$uavdt = 'E:/codexproject/epv32_aerial_vehicle_20261205'
$detVal = 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_road_views_20261205/VisDrone2019-DET-val.zip'
$onnx = "$previous/aerovision-full-fp32.onnx"

python -B "$here/fresh_mot.py" --det-archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/visdrone-train.zip' $detVal --previous $tracks --out "$work/fresh_mot"
python -B "$here/fresh_obb.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_selection_20261205/uav_obb.zip' --out "$work/obb_test"
python -B "$here/compare_selection.py" --night $night --previous $previous --uavdt $uavdt `
  --model $onnx --classifier 03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck `
  --out "$work/compare" --fresh "$work/fresh_mot" "$work/obb_test"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_30mhz `
  -ImageTestPath "$work/compare/held/inputs.npz" -ImageResults "$work/compare/board.csv"
python -B "$here/selection_board_report.py" --inputs "$work/compare/held" --board "$work/compare/board.csv" --out "$work/report"
```

下载 UAV-OBB v4 的 ZIP 后存为 `$work/uav_obb.zip`。复跑夜景原图的准备命令见夜景研究（../image_night_vehicle_20261205/README.md）。复跑脚本使用支持 DirectML 的 ONNX Runtime，通过 `--device` 选用适配器。解压工程从外部目录接板时，使用已有的 `-CredentialPath`。 模型加速运行环境（../image_night_acceleration_20261205/README.md） · 原图顺序和逐次实板输出（board_outputs.zip）

## 独立解压验收

在独立解压目录里重建夜景固件，八个输出与包内逐字节一致，AutoTile 现有 29 项检查通过。找卡车的命令交替提交新机位原图、短语音和 UAVDT 夜景，并复交开头的照片。三处卡车样例都确认为卡车，短语音认作 `yes`。没有可见卡车的样例仍输出板上的十类分数，确认结果为假。找汽车的实际命令也通过。 重建结果（unpacked_rebuild.csv） · 实际提交记录（unpacked_switch.csv）

用 GPU 对同一批 31 张新原图按自动、指定卡车、指定卡车、自动的顺序各跑一次。首张单列外，每档有 60 次实测，单张往返中位数分别为 33.150 和 34.037 ms，第 95 百分位分别为 77.752 和 75.332 ms。板内每遍第二层均为 28,381 周期。 往返测量（raw_summary.csv） · 逐张时间和结果（raw_timing.csv）

前一工程包的 624 个自动取景输入在本版得到相同的十类分数和整网周期。原 38 分 49 秒混噪录音用正式设置重播，总命中 68 / 192、混噪段 28 / 96、两类误触发 6 次和 0 次。9,313 个窗的 111,756 个分数和各窗触发决定与上版实板和电脑整数复算逐项相同。 混噪统计（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
