# 猫狗背景配对与高空车辆实板复验

## 猫狗照片

从 Oxford-IIIT Pet 官方训练部分取 1,440 张训练图，另取 300 张开发图。按品种分开，两类共留出 8 个品种用于开发。每张照片生成一对输入，保留宠物和轮廓，背景替换为另一物种照片中的背景。对照组两次使用原背景。两组共用相同的照片抽样、左右翻转顺序、训练轮数、模型结构和整数导出方法。以两个现有 12×12 权重起点分别做配对训练，并用 CIFAR-10.2、CIFARNet 和地面车辆训练图维持十类分类。换背景操作只出现在训练和开发数据准备阶段。 Oxford 官方标注（https://www.robots.ox.ac.uk/~vgg/data/pets/） · 前景与背景分别处理的公开研究（https://openaccess.thecvf.com/content/CVPR2022W/HCIS/html/Lee_Improving_Robustness_to_Texture_Bias_via_Shape-Focused_Augmentation_CVPRW_2022_paper.html）

新评估取 AFHQ 作者划出的 500 张猫和 500 张狗。另外使用 Oxford 官方测试抽取的 600 张图，以及三套此前使用的十类数据。AFHQ 的小图及镜像与此次训练、开发所用原图和已有 COCO 训练、开发图比较，未发现达到同图筛选相似度的样本。AFHQ 以脸部近照为主，单独列结果。所有图片均在 PYNQ-Z2 以 30.303 MHz 运行一次完整十类分类。 AFHQ 作者资料及划分（https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq）

| 图源 | 原猫类版 | 上一套猫狗联合权重 | 换背景训练后的宠物权重 |
| --- | ---: | ---: | ---: |
| AFHQ，1,000 张 | 563 | 644 | 672 |
| Oxford 官方测试，600 张 | 266 | 324 | 347 |
| CIFAR-10 官方测试，10,000 张 | 5,972 | 5,882 | 5,607 |
| CIFAR-10.2，2,000 张 | 986 | 967 | 910 |
| CIFARNet，9,862 张 | 4,693 | 4,670 | 4,658 |
| 合计，23,462 张 | 12,480 | 12,487 | 12,194 |

相比上一套猫狗联合权重，AFHQ 改对 83 张、改错 55 张，净增 28 张，猫与狗分别多认对 8 张和 20 张。Oxford 改对 68 张、改错 45 张，净增 23 张，猫与狗分别多认对 5 张和 18 张。新旧两套的平均板内用时均为约 49,078 周期，对应 1.620 ms。专用权重面向宠物原图。赛用十类图像继续使用已有的通用权重。

在提高原分类保留强度的配对训练中，以两个权重为起点，换背景相对仅使用原背景，五图源总正确数分别增加 44 张和 34 张。AFHQ 分别少 20 张和 4 张，Oxford 分别少 1 张和 1 张，说明训练时保留原分类的力度会改变收益所在的来源。 逐来源结果（pet_board_sources.csv） · 逐类别和误判去向（pet_board_classes.csv）

采用普通强度训练时，发布权重的起点上，换背景相对只用原背景在 AFHQ 与 Oxford 各净增 5 张，五图源总体净增 48 张。另一起点在同样两批宠物图上合计从 913 到 919，AFHQ 多 6 张，Oxford 正确数相同。两组在各自相同的训练上限内，分别从开发集选取轮次。 另一起点实板结果（pet_mixed_board_sources.csv） · 各套固件逐图输出（pet_board_outputs.zip）

## 航拍车辆

复查看到，UAVDT 侧向两辆卡车在原自动取景与航拍取景下都未选中目标车框中心。M0802 的目标在标注框内放大后可认出；M0606 用航拍权重即使看标注框仍认作汽车。两处失误分别涉及取景和分类。 上一轮逐图结果（../image_aerial_vehicle_20261205/board_per_photo.csv）

新增 Songdo Vision 官方测试图。从韩国松岛的 4K 俯视画面按图像编号取 151 张，编号至少间隔 10。86 张的标签是画面中心附近的主要车辆，其中 65 辆汽车和 21 辆卡车；另 65 张含指定卡车，单列目标框对照。原数据在约 140 至 150 米高度拍摄；发布的图片标注未附车辆跟踪编号，因此按抽取画面计数。 数据采集与官方测试划分（https://zenodo.org/records/21728430）

从 VisDrone 开发图试两种中心取景方式。第一种在第一次定位不可信时放大后重新定位。第二种直接放大画面中心，用原始像素保留细节，仍只执行一次定位。当框置信度低于 0.36 或框中心偏离超过原中心正方形边长的 0.22，开发集选中的方案取中央区域。140 张开发图中，卡车从 8 到 10 / 15，汽车从 98 到 93 / 125。随后固定设置在 Songdo 按相同方式对照。 开发取景对照（zoom_development.csv） · 选定取景设置（zoom_choice.csv）

| 松岛实板输入 | 原道路取景和权重 | 现用航拍取景和权重 | 航拍权重加中心回退 |
| --- | ---: | ---: | ---: |
| 主要车辆，86 张 | 19 | 37 | 32 |
| 其中汽车，65 张 | 17 | 26 | 19 |
| 其中卡车，21 张 | 2 | 11 | 13 |
| 另取指定卡车，65 张 | 17 | 37 | 46 |

在混合车辆原图上用现用航拍档多认对 18 张。中心回退比现用航拍档多认对 2 辆卡车、少认对 7 辆汽车；航拍入口采用原来的取景条件。在另取的 65 张卡车图上，同一航拍权重用原道路取景认对 45 张，用标注框放大认对 26 张，说明这些画面中的场景信息仍能影响卡车判断。 逐组和逐类统计（songdo_board_by_group.csv） · 逐图输出（vehicle_board_outputs.zip）

## 道路和航拍固件

将已经测过的池化向量复用应用到道路和航拍 12×12 固件。分类器分两段计算十类点积，先复用寄存器中的七组输入，再读取最后一组。固定各自的权重和现用取景，3,761 张道路输入与 933 个航拍输入的十类分数逐项相同。两档池化加分类均从 3,859 降到 3,820 周期，每张整网都省 39 周期，第二层仍为 28,521 周期。已将两档固件合入工程。常驻固件从 22,552 增至 22,576 字节，剩余栈为 18,948 字节。 配对实板统计（vehicle_timing.csv） · 分类层改法（../image_animal_pairs_20261205/README.md）

## 运行和复现

```powershell
$study = '03_实验与结果/results/bench/image_object_background_20261205'
$work = 'E:/codexproject/epv32_object_background_20261205'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_pet_background_30mhz -InputPath $petPhoto
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Aerial -InputPath $vehiclePhoto
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput -ImageHighBundle "$study/weights/vehicle_selected_replacement" -OutputDirectory "$work/pet_rebuilt"
```

新权重用于以宠物为主体的原始照片。解压到独立目录时用 `-CredentialPath` 引用已有的板卡登录文件。复跑道路、航拍的新版固件时保留 `-ReuseClassifierInput`，将 `-ImageHighBundle` 换成 道路权重（../image_vehicle_view_20261205/weights/small_ordinary_ordinary） 或 航拍权重（../image_aerial_vehicle_20261205/weights/small_ordinary_plain）。

```powershell
python -B "$study/prepare_pets.py" oxford --parquet 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_object_background_20261205/oxford-train.parquet' --annotations "$work/oxford-annotations.tar.gz" --out "$work/pets"
python -B "$study/prepare_pets.py" afhq --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_object_background_20261205/afhq.zip' --out "$work/afhq"
python -B "$study/prepare_songdo.py" --policy 03_实验与结果/results/bench/image_aerial_vehicle_20261205/crop_selected.csv --out "$work/songdo"
python -B "$study/tune_aerial_zoom.py" holdout --holdout "$work/songdo" --choice "$study/zoom_choice.csv" --out "$work/vehicle_board"
```

Oxford 训练图像来自 Oxford 原图的训练分片镜像（https://huggingface.co/datasets/timm/oxford-iiit-pet/tree/main/data），标注使用 Oxford 官方分发。训练用 `train_pets.py`，起点为 `image_cifar102_adaptation_20261205/vehicle_selected` 和 `image_resolution_20261205/mixed12`。以 `--general-train` 和 `--general-dev` 分别传 CIFAR-10.2（../image_cifar102_adaptation_20261205/README.md）、CIFARNet（../image_animal_pairs_20261205/README.md） 与 地面车辆（../image_resolution_router_20261205/README.md） 的各自训练和开发数组。地面车辆使用各数组末档取景输出来生成只含 `images`、`labels` 的文件。偏重保留原分类的一组加 `--pet-weight .07 --preservation 2.0 --learning-rate-scale .5`。原训练开发表（pet_development_regular.csv） · 提高保留强度后的开发表（pet_development.csv）

批量用 `board_pets.py prepare` 指定各图源的数组和名称。用单遍入口跑每个权重，以 `board_pets.py compare` 传入同图的两个实板输出文件，重算各来源及类别变化。可用 `prepare_songdo.py --archive` 指定下载的官方 ZIP，否则按需读取原文件中的图片字节。

## 独立解压复验

宠物和航拍固件从独立解压位置重新生成，16 个文件与包内逐字节一致。AutoTile 29 项检查通过。两档分别以正常入口交替提交原图、短语音、同一张原图，照片的十类分数和周期都与批量实板一致，短语音均识别为 `yes`。 独立构建（unpacked_rebuild.csv） · 交替提交结果（unpacked_switch.csv）

从同一解压目录以正式语音设置播放原 38 分 49 秒的混噪录音。总命中 68 / 192，混噪段 28 / 96，两类误触发分别为 6 次和 0 次。9,313 个窗的 111,756 个分数和每窗触发决定均与上一工程包的实板结果及电脑端整数复算逐项一致。 混噪统计（unpacked_original_mix.csv） · 逐窗结果（unpacked_original_mix.zip）
