# 航拍车辆识别与第二层卷积实板对照

在 PYNQ-Z2 上以 30.303 MHz 验证 RV32IM 端侧神经网络加速芯片原型。电脑对原图取景，自研 RISC-V 核运行一次 12×12 整数分类。航拍配置通过 `-RoadFraming Aerial` 选择。

## 换来源后容易认错的原因

同一张图、同一套 32×32 权重对照中，先把图缩为 10×10 再放回原尺寸，STL-10 的卡车从 494 降到 294 / 800，猫从 288 降到 268，狗从 273 降到 259。CIFAR-10 的猫从 587 降到 482、狗从 692 降到 548。另取 104 张带主体轮廓的 COCO 图，只替换轮廓外的背景，78 张在两种替换背景之间改变分类，其中猫 13 / 18、狗 15 / 18、汽车 14 / 18、卡车 12 / 18。缩图和背景都能独立改变预测。 分辨率与背景配对结果（../image_conv2_20261205/README.md）

航拍原图经常包含多辆车。按作者标注查看取景中心是否落在要分类的车辆上，UAVDT 的 169 张图从 11 张提高到 45 张，伊拉克的 68 张原图从 1 张提高到 18 张。两种取景使用同一定位模型。新配置定位时先把画面中央 76% 放到 416×416，优先取距中心较近的车框，再以原始像素保留长宽比例和外围场景。取景条件和两种训练都在 VisDrone 开发集上选择。 取景设置逐项对照（crop_development.csv）

## 独立图片实板结果

使用 VisDrone 的 713 张训练图，其中 470 张汽车、243 张卡车，另用此前的地面训练图保留场景多样性。按原始序列分训练与开发，共 140 张开发图。两个起点各比较普通训练和 90 度旋转训练，每对使用同样图片、随机抽样次数和训练长度。训练完成后在开发集选定普通训练候选。随后才使用 UAVDT 和伊拉克航拍图。UAVDT 从官方测试录像中每个跟踪编号最多取一帧，共 20 段录像。伊拉克原图按文件名的序列前缀分组，同组所取帧编号至少间隔 12。 VisDrone 作者数据（https://github.com/VisDrone/VisDrone-Dataset） · UAVDT 作者数据（https://sites.google.com/view/daweidu/projects/uavdt） · 伊拉克航拍原图和标注（https://zenodo.org/records/7401615） · 开发集训练对照（training_development.csv）

| 图片来源 | 原取景与原权重 | 新取景与原权重 | 新取景与航拍权重 |
| --- | ---: | ---: | ---: |
| UAVDT 官方测试，20 段录像 | 71 / 169 | 86 / 169 | 103 / 169 |
| UAVDT 俯视，4 段录像 | 14 / 47 | 14 / 47 | 16 / 47 |
| UAVDT 侧向 | 34 / 62 | 44 / 62 | 55 / 62 |
| UAVDT 前向 | 23 / 60 | 28 / 60 | 32 / 60 |
| 伊拉克原图，23 组 | 32 / 68 | 35 / 68 | 36 / 68 |

两批原图合计从 103 到 139 / 237，准确率提高 15.19 个百分点，改对 49 张、改错 13 张。在 UAVDT 中，俯视卡车从 0 到 3 / 3，侧向从 1 到 0 / 2。伊拉克原图中的卡车从 1 到 0 / 6。另取含指定卡车的 74 张不同原图，沿用原取景与原权重认对 2 张，新取景与航拍权重认对 22 张；按标注框直接裁同一目标时，原权重认对 6 张，航拍权重认对 10 张。UAVDT 的俯视卡车在两种自动取景中均未选中标注框内的中心，三张新增正确涉及整图和周边画面的信息。 逐来源、录像和分类结果（board_by_group.csv） · 逐图取景与预测（board_per_photo.csv）

同样的航拍权重输入 CIFAR-10.2 时，由原道路权重的 899 降到 815 / 2,000；Tallinn 从 38 降到 32 / 65。航拍权重限于可选入口，赛用图像入口仍用原 CIFAR-10 权重。

## 第二层卷积

同一块输出内，每个输入激活移到第一次参与点积前读取，相邻位置继续复用已载入的字。较早用完的输入可先退出整数寄存器，后续输入可用其寄存器。乘数、权重和输出块尺寸沿用原方案。固定原道路权重的 3,761 个输入，全部十类整数分数逐图一致，第一层 16,305 周期和池化分类 3,859 周期逐次相同。第二层由 29,579 降到 28,521 周期，整网每张均省 1,058 周期，平均从 50,175.67 到 49,117.67 周期。程序及静态占用分别为 22,552 字节和 29,668 字节。 代码生成（../../../../02_验证与工具/tools/autotile/codegen.py） · RTL 访存计数（conv2_read_counts.txt）

在 RTL 仿真里，12×12 每遍仍执行 9,216 次整数点积，读取 6,336 个 32 位权重字和 3,456 个激活字，激活以外的标量读取由 92 次降到 20 次。10×10 仍为 5,184 次点积、3,456 个权重字和 1,920 个激活字，激活以外的标量读取由 12 次降到 10 次。 复跑程序（profile_conv2.py）

赛用 10×10 均衡档和两套 12×12 单遍档均采用新读数顺序。10×10 在五个来源的 21,469 张图上，全部首遍分数、最终分数和是否镜像均逐图相同。固件从 21,220 减到 21,204 字节。航拍配套的 933 个输入逐图重跑后，分数和预测均相同。三套配置沿用测试时的 FPGA 配置与主频。 分图源周期（conv2_board.csv） · 逐图实板输出（board_captures.zip）

后续工程将池化输入的复用加入道路和航拍两档。以下表格保留卷积改动当时的实测。同权重叠加分类层提速后，两档在原输入上每张进一步少 39 周期。 两层改动合并后的实板结果（../image_object_background_20261205/README.md）

| 实板测量 | 原周期 | 新周期 | 节省 |
| --- | ---: | ---: | ---: |
| 10×10 第二层，每遍 | 16,385 | 15,789 | 596 |
| CIFAR-10 官方 10,000 张，含镜像每张平均 | 52,751.97 | 51,831.92 | 920.05 |
| 10×10 五来源 21,469 张，含镜像每张平均 | 53,918.70 | 52,978.80 | 939.90 |
| 12×12 第二层，每遍 | 29,579 | 28,521 | 1,058 |
| 12×12 航拍单遍，933 个输入每张平均 | 50,175.32 | 49,117.32 | 1,058 |

## 使用和复跑

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $images -ImageResults ./images.csv
```

在独立解压目录执行时，`-CredentialPath` 指向已有的本机板卡登录文件。构建航拍可选档时，用 `-ImageHighBundle 03_实验与结果/results/bench/image_aerial_vehicle_20261205/weights/small_ordinary_plain`。构建赛用 10×10 档时加 `-ReuseClassifierInput`。均调用 共用板卡构建程序（../../../../02_验证与工具/tools/build_shared_inference.ps1），可用 `-PrepareOnly` 单独生成固件。

### 数据、配对训练与分类复验

准备 VisDrone 官方训练包、UAVDT 官方标注与录像属性包、作者原图 ZIP，以及伊拉克作者提供的未增强 VOC 归档。UAVDT 图片脚本按官方帧号读取 公开归档镜像（https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/tree/main） 中的对应图片字节，无需解压整个归档。开发与训练中的地面数据仍用 道路划分（../image_resolution_router_20261205/README.md） 和 CIFAR-10.2 划分（../image_cifar102_adaptation_20261205/README.md）。

```powershell
$here = '03_实验与结果/results/bench/image_aerial_vehicle_20261205'
$work = 'E:/codexproject/epv32_aerial_vehicle_20261205'
$road = 'E:/codexproject/epv32_vehicle_resolution_router_20261205'
$cifar = 'E:/codexproject/epv32_cifar102_adaptation'
$weights = '03_实验与结果/results/bench/image_domain_train_20261205/weights'
python -B "$here/prepare_aerial.py" --partition training --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/visdrone-train.zip' --out "$work/training"
python -B "$here/prepare_aerial.py" --partition development --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/visdrone-train.zip' --out "$work/development"
python -B "$here/choose_aerial_crop.py" --data "$work/development" --model 03_实验与结果/results/bench/image_vehicle_view_20261205/weights/small_ordinary_ordinary --out $here
python -B "$here/train_aerial.py" --training "$work/training" --development "$work/development" --policy "$here/crop_selected.csv" --road "$road/data" --cifar-training "$cifar/cifar102_split_train.npz" --cifar-development "$cifar/cifar102_split_dev.npz" --start "$weights/small_ordinary" --start "$weights/road_ordinary" --out "$work/weights"
python -B "$here/prepare_uavdt.py" --annotations 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip' --attributes "$work/uavdt-attributes.zip" --catalog "$work/uavdt_official_catalog.bin" --policy "$here/crop_selected.csv" --out "$work/uavdt"
python -B "$here/prepare_iraq.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/iraq_vehicle_voc.zip' --policy "$here/crop_selected.csv" --out "$work/iraq"
python -B "$here/prepare_iraq.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/iraq_vehicle_voc.zip' --policy "$here/crop_selected.csv" --out "$work/iraq_trucks" --truck-targets --exclude "$work/iraq/photos.csv"
python -B "$here/board_aerial.py" prepare --aerial "$work/uavdt" "$work/iraq" "$work/iraq_trucks" --out "$work/board_aerial"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_aerial_vehicle_30mhz -ImageTestPath "$work/board_aerial/inputs.npz" -ImageResults "$work/board_aerial/hardware.csv"
```

原道路权重和三套训练对照均可用相同的批量入口复跑，更换 `-OverlayDirectory` 并在临时构建目录下提供 `-ImageModelDirectory`。用 `board_aerial.py compare` 指定输入顺序、原权重输出与多个候选输出，可逐图重新计算分类变化。完整的初始输入另加 固定摄像头与地面图（../image_subject_detail_20261205/README.md） 和 CIFAR-10.2；这些图在 `prepare` 中分别用 `--road` 和 `--cifar` 提交。

第二层访存复跑时，分别从上一工程包和本包生成同权重的 10×10 与 12×12 固件。10×10 构建带 `-ReuseClassifierInput`，12×12 使用原道路权重 `03_实验与结果/results/bench/image_vehicle_view_20261205/weights/small_ordinary_ordinary`。把四个构建目录依次传给 `profile_conv2.py` 的 `--previous10`、`--current10`、`--previous12`、`--current12`。用 `--out` 指定临时目录，`--report` 指定输出文件；工具链的 `nm` 可通过 `--nm` 指定。

## 解压目录验收

从独立解压目录重建赛用及航拍固件，两套各八个输出文件与包内逐字节一致，AutoTile 的 29 项检查通过。用正常入口交替提交航拍原图、短语音及重复图片，三张航拍照片的分类、分数和周期与完整实板输入对照一致。赛用均衡档同样完成图片、短语音、重复图片的顺序提交。 独立重建（unpacked_rebuild.csv） · 交替提交结果（unpacked_switch.csv）

航拍配置加载同一份 FPGA 配置，以正式语音设置重播原 38 分 49 秒录音。命中 68 / 192，混噪段命中 28 / 96，两类误触发为 6 次和 0 次。9,313 窗的 111,756 个分类分数及每窗触发决定与上一工程包实板结果和本机整数复算逐项一致。 混噪统计（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
