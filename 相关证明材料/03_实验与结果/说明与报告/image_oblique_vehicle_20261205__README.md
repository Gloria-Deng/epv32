# 侧向航拍车辆复验

## 独立测试

从未用于本轮训练和选设置的 UAVDT 两段侧向录像 M1304、M1306 取 65 辆车，每个跟踪编号只选一帧。含汽车 59 辆、卡车 6 辆。其中中心附近的主要目标为 30 辆汽车和 3 辆卡车。其余 32 辆同时保留原图和标注框输入，用于检查指定目标。另从 UAVDT 官方测试的 9 段侧向录像取 83 辆车，单列已有来源上的复查结果。 UAVDT 作者资料（https://sites.google.com/view/daweidu/projects/uavdt）

从 DroneVehicle 官方测试部分抽取 216 张可见光照片，帧号间隔至少 8。144 张有明确的中心车辆，汽车、卡车各 72 张；另取 72 张包含指定卡车的原图。样本包括白天和夜间，没有逐帧拍摄角度标签，因此单列为可见光航拍来源。测试只读取彩色图片，仍由 PYNQ-Z2 上的自研 RISC-V 核运行一次 12×12 整数分类。 DroneVehicle 作者资料（https://github.com/VisDrone/DroneVehicle） · 彩色测试图与标注镜像（https://huggingface.co/datasets/nonameplease/DroneVehicleNoBorder）

## 取景对照

每张原图分开比较道路取景、现用航拍取景、更偏向中心的取景和标注框取景。三种航拍取景对照复用同一次车辆定位输出，改变的只有选框时对中心距离、框大小的偏好。在与测试录像互斥的 6 段侧向开发录像中，现用取景认对 30 / 37 个主要目标。最偏向中心且不按框大小加权的方案命中目标中心由 13 提高到 17，正确数由 30 降到 29。分类用的取景沿用现用方案，另一个方案提供实板对照。 开发集选框结果（framing_development.csv）

固定现用航拍权重，预留两段侧向录像的 6 辆卡车在自动取景下认对 1 辆，在标注框输入中认对 3 辆。两辆原来判错的车在标注框输入中得到纠正，另三辆在两种输入中都判错。DroneVehicle 的 72 张中心卡车原图从 28 张正确到 32 张正确。按同一辆车配对计算，11 张纠正、7 张从正确变为错误。 按车框分组的实板对照（crop_effects.csv）

## 重训和暗部调整

两个 12×12 权重起点使用相同的抽样次数、训练轮数和硬件。对照继续使用 VisDrone 图像。侧向补训加入 6 段 UAVDT 原始训练录像的 75 帧，含 7 辆卡车的 17 帧、26 辆汽车的 58 帧。扩大训练的一组再加入 DroneVehicle 官方验证部分的 103 张彩色照片，含 53 张卡车与 50 张汽车。官方测试照片仍单独使用。此次取样的验证图与测试图经缩图和镜像相似度比较，没有达到同图筛选相似度的样本。每组仍参考同一批地面训练图及原分类分数，使用同样的校准输入，在同一批开发图上选轮次和整数权重插值比例。 训练对照（training_development.csv） · 扩大训练结果（expanded_training_development.csv） · 图像相似度比较（drone_split_comparison.csv）

| 同一自动取景下的实板结果 | 现用航拍权重 | 卡车补训权重 |
| --- | ---: | ---: |
| DroneVehicle 中心卡车，72 张 | 28 | 38 |
| DroneVehicle 中心汽车，72 张 | 38 | 30 |
| DroneVehicle 指定卡车，72 张 | 22 | 34 |
| 新 UAVDT 两段侧向录像的卡车，6 辆 | 1 | 1 |
| Songdo 主要目标，86 张 | 37 | 34 |
| Songdo 主要卡车，21 张 | 11 | 12 |
| CIFAR-10.2，2,000 张 | 815 | 836 |

卡车补训版在 DroneVehicle 中心卡车中提高 13.89 个百分点，总体两类合计净增 2 张。卡车补训权重按需选择。各套固件每次第二层为 28,521 周期，整网约 49,078 周期（1.620 ms），使用同一份 30.303 MHz FPGA 配置。 按录像和类型分类（board_by_group.csv） · 实板逐图数据（board_outputs.zip）

暗部调整在 32×32 取景图上用亮度第 90 百分位决定是否统一提高三个颜色通道的亮度。用 85 张侧向开发图的原曝光和三种压暗输入选择阈值和幅度。选出的设置在 255 张压暗图上从 215 到 214 张正确，原曝光图为 66 / 85。另在真正的航拍原图上以同一套设置上板。 暗部处理开发对照（light_development.csv）

真实拍摄中有 31 张图进入暗部调整，DroneVehicle 两批各净增 1 张。预留侧向录像的正确数相同。取景入口采用原曝光。 暗部处理实板结果（light_board.csv）

## 航拍定位模型对照

在电脑上试用按 VisDrone 训练的 AeroVision YOLO11n。以开发录像选择 640 像素输入，仍在 RV32 上用原权重做十类分类。DroneVehicle 144 张中心车辆的选框中心命中从 23 到 65，正确数从 66 到 76。两段预留录像的 33 个主要目标中，框中心命中从 19 到 29，原航拍权重识别正确从 21 到 23。6 辆卡车中多找回 1 辆，其中三个主要目标均能选中框中心，识别正确两辆。其余三个指定卡车仍未选中目标。新定位在 DroneVehicle 指定卡车组上从 22 降到 13 / 72，因此作为取景对照保留。 定位模型作者和权重（https://github.com/puneetpal-singh/aerovision-lab/releases/tag/onnx-fp32-v0.1） · 定位换模实板对照（locator_board.csv）

同一台电脑测量 364 张图的定位和取景中位用时，从 24.602 增至 79.809 ms，计时从照片解码完成后开始。新定位输出送到同一内核比较，两档仍各运行一次推理。 电脑端用时（locator_timing.csv） · 逐图定位和分类结果（locator_outputs.zip）

## 运行与复现

```powershell
$study = '03_实验与结果/results/bench/image_oblique_vehicle_20261205'
$work = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$old = 'E:/codexproject/epv32_aerial_vehicle_20261205'
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -OverlayDirectory 03_实验与结果/results/pynq_z2/image_aerial_truck_30mhz -InputPath $photo
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput -ImageHighBundle "$study/weights/small_ordinary_plain_extra_side" -OutputDirectory "$work/rebuilt"
python -B "$study/prepare_oblique.py" uavdt --source-dir $old --partition fresh --per-label 65 --out "$work/uavdt_fresh"
python -B "$study/prepare_oblique.py" drone --subset test --annotations "$work/drone_test_rgb.json" --per-label 72 --out "$work/drone"
```

用同一个 UAVDT 准备命令指定 `--partition train`、`dev` 和 `test`，分别生成其他三组，`--per-label` 设为 90。准备 DroneVehicle 补充训练输入时指定 `--subset val --per-label 50` 并传验证标注。调用 `fit_side.py` 时传本轮的 UAVDT 训练和开发目录，以及上一版的 VisDrone 训练、开发目录。训练脚本在抽样和量化之前按录像编号排除 M13。两起点使用 `image_aerial_vehicle_20261205/weights` 下的 `small_ordinary_plain` 和 `road_ordinary_plain`。扩大训练的一组用 `--extra-side` 传 DroneVehicle 验证输入。地面数据和 CIFAR 划分沿用 上次航拍训练的路径（../image_aerial_vehicle_20261205/README.md）。用 `board_inputs.py` 生成实板输入，选择 `--geometry neutral_near` 复跑更重视中心的对照。

在独立解压目录运行时加 `-CredentialPath` 引用已有的板卡登录文件。定位比较用 `external_locator.py` 读取作者提供的 ONNX 模型，再将生成的图像数组用航拍权重和卡车补训权重各跑一遍。

## 解压目录验收

卡车补训固件从独立解压目录重建，八个输出与包内逐字节一致。AutoTile 29 项检查通过。用正常入口交替提交一张原始航拍照片、短语音和同一张航拍照片，分别识别为卡车、`yes`、卡车。两次图片的十类整数分数和周期均与批量实板结果一致。 独立重建（unpacked_rebuild.csv） · 交替提交结果（unpacked_switch.csv）

正式语音设置在同一解压目录重播原 38 分 49 秒的混噪录音。总命中 68 / 192，混噪段为 28 / 96，两类误触发为 6 次和 0 次。9,313 个窗的 111,756 个分数和每窗触发判断与上一版及电脑复算逐项一致。 混噪实板对照（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
