# 车辆朝向训练与独立画面实板复验

研究同一套 12×12 INT8 权重能否利用车头、车尾和侧面的训练标注区分汽车与卡车。在两个车载模型上分别冻结两层卷积、四区池化和其余八类分类权重。普通训练与朝向均衡训练使用相同图片、相同迭代上限以及相同设置范围。均衡训练在各车类内把车头、车尾、侧面各自的训练权重加总为相同值。上板仍使用原 128 个特征和十类整数分数。

## 图片与划分

| Vehicle Orientation Dataset 真实照片 | 车头 | 车尾 | 侧面 | 合计 |
|---|---:|---:|---:|---:|
| 汽车 | 237 | 487 | 116 | 840 |
| 卡车 | 223 | 360 | 37 | 620 |

每张照片给训练提供两种自动取景。另用原 MIO-TCD、BDD100K 与 CIFAR-10.2 训练图保持其他来源。选择权重时使用 AAU 的 Egensevej、Hjorringvej，以及既有 BDD100K 和 CIFAR-10.2 开发集。AAU 其余五个路口、Tallinn、FishEye8K 和独立的 UAV-OBB 数据用于实板对照。UAV-OBB 的整场测试按主要目标计分，另取一批带四角标注的车辆验证按原长轴转正时还能不能辨别车辆形状。两种拍摄视角的纵横数据均来自作者标注。 Vehicle Orientation Dataset（https://github.com/sekilab/VehicleOrientationDataset） · UAV-OBB 作者论文和数据（https://pmc.ncbi.nlm.nih.gov/articles/PMC13092195/） · 按可见部位对齐的公开研究（https://arxiv.org/abs/2004.05021）

## 旧 KITTI 样本复查

对原 210 张照片重新读取 KITTI 的官方观察角。原标签 `Truck` 的 82 帧中，56 帧是同一行车段持续拍到的同一辆红色货车，13 帧能从原图确认是公交车。后者包括原标签中全部 2 张侧拍画面。以下保留全部原标签的历史对照，同时列出逐录像统计，人工复查的公交帧单独核算。 逐帧复查（kitti_vehicle_review.csv） · KITTI 官方资料（https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d）

为比较车尾画面的上下区域，在固定人工框与保留场景的输入中，分别把车框上三分之一和下三分之一降为 2×2 后放回同一位置。现用车载模型的原自动取景在官方卡车计数中认对 68 / 82，排除已辨出的公交帧及这段红色货车录像后为 5 / 13。这 13 帧来自 5 段录像。车尾子集仅剩另一段录像的 3 帧，原图认对 3 张，模糊上部后为 2 张，模糊下部后为 3 张。当前结果适用于选定车框内的上下区域。 逐录像汇总（kitti_drive_review.csv）

## PYNQ-Z2 实板结果

以下比较现用车载权重和从它出发重训的两套候选。各批使用同样的矩形取景。UAV-OBB 的两项对照分别使用自动取景和人工四角转正。

| 图源或输入 | 图片数 | 现用车载 | 普通重训 | 朝向均衡重训 |
|---|---:|---:|---:|---:|
| FishEye8K，13 台相机 | 186 | 77 | 92 | 90 |
| AAU 五路口 | 182 | 80 | 93 | 93 |
| Tallinn | 65 | 31 | 38 | 40 |
| 原四批车载照片 | 821 | 397 | 435 | 431 |
| UAV-OBB 自动取景 | 43 | 9 | 14 | 13 |
| UAV-OBB 人工四角转正 | 97 | 40 | 51 | 52 |
| CIFAR-10.2 官方测试 | 2,000 | 936 | 899 | 908 |

三批固定摄像头合计从 188 到 223 / 433 张，改对 44 张、改错 9 张。卡车分别为 FishEye8K 4→9 / 40、AAU 8→13 / 54、Tallinn 5→5 / 20。两批多认出的 10 张卡车分布在 7 台相机或路口。FishEye8K 的 camera10 虽多认对 3 辆卡车，总正确数仍从 14 到 11 张。UAV-OBB 自动取景批次均为汽车。四角转正的 97 张目标中有 26 辆卡车，三套模型均认对 2 辆。 逐组与分类对照（board_by_group.csv） · 逐图结果（board_per_photo.csv） · 完整实板输出（board_captures.zip）

普通重训随包提供为可选的道路模型。按朝向均衡重训在这组开发选择中对鱼眼卡车少认对 1 张、AAU 卡车少 2 张，在 Tallinn 总计多认对 2 张。原 BDD100K 的 292 张中，普通重训总正确数从 165 到 171，卡车从 60 到 54。两种训练分别根据相同开发数据选设置，选中的 VOD 训练权重不同。标准 10×10 图像入口使用赛用权重。 选定训练设置（selected.csv）

固定同样的数据来源权重、正则强度和新旧权重插值比例时，两起点各有 24 组开发集配对。以两路口、两车类的平均正确率计，现用起点按朝向均衡后 2 组提高、12 组降低、10 组持平。另一起点 10 组提高、9 组降低、5 组持平。 现用起点的配对数据（small_ordinary_development.csv） · 另一起点的配对数据（road_ordinary_development.csv）

六套固件在同一份 30.303 MHz FPGA 配置上各运行 5,838 个输入。35,028 次推理每张运行一遍，所有分类输出都经整数参考复算。第二层每次均为 29,579 周期，现用车载权重的整网平均用时为 50,175.25 周期，可选版为 50,175.17 周期。可选版使用常驻固件 22,552 字节，静态占用 29,668 字节。 资源与实板输出（board_captures.zip）

## 解压目录验收

从新解压目录以正常照片入口提交 FishEye8K、AAU、Tallinn 的原图，并交替提交一条短语音。结果依次为卡车、`yes`、卡车、汽车和同一张卡车。每张照片的十类分数和周期均与整批结果一致。批量入口通过可选目录自动匹配权重，12 张独立抽查的分数和层周期均相同。原有 140 份板卡配置和推理固件逐字节与上一版一致，AutoTile 的 29 项检查通过。 原图及短语音交替提交（unpacked_switch.csv） · 批量入口校对（unpacked_batch.csv）

从独立解压目录选择新的可选板卡目录，以正式语音设置播放原 38 分 49 秒混噪录音。检出 68 / 192，混噪部分 28 / 96，两类误触发为 6 次和 0 次。9,313 窗的 111,756 个分类分数及每窗触发决定均与上一版实板结果和电脑复算一致。 混噪统计（unpacked_original_mix.csv） · 逐窗实板输出（unpacked_original_mix.zip）

## 使用和复跑

在源码或解压目录执行。普通照片、录音和既有取景命令都可照常使用。以下为矩形取景加可选道路权重。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -RoadFraming Detail -OverlayDirectory 03_实验与结果/results/pynq_z2/image_vehicle_view_30mhz -InputPath $photo
```

以下为训练和复验命令。从 作者下载说明（https://github.com/sekilab/VehicleOrientationDataset#download-dataset） 取 Part 5，UAV-OBB 原归档由其论文的资料页提供。AAU、Tallinn、FishEye8K 与路测原图跟随此前目录。 固定摄像头数据准备（../image_fixed_vehicle_20261205/README.md） · 车辆细节输入（../image_subject_detail_20261205/README.md）

```powershell
$study = '03_实验与结果/results/bench/image_vehicle_view_20261205'
$work = 'E:/codexproject/epv32_vehicle_view_20261205'
$old = 'E:/codexproject/epv32_fixed_vehicle_20261205'
$detail = 'E:/codexproject/epv32_subject_detail_20261205'
$road = 'E:/codexproject/epv32_vehicle_resolution_router_20261205'
$cifar = 'E:/codexproject/epv32_cifar102_adaptation'
$weights = '03_实验与结果/results/bench/image_domain_train_20261205/weights'
$kitti = 'E:/codexproject/epv32_vehicle_margin_20261205/sets/data_object_label_2.zip'
python -B "$study/prepare_vod.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_view_20261205/vod-part5.zip' --out "$work/vod"
python -B "$study/fit_view_balance.py" --vod "$work/vod/training.npz" --mio "$old/mio/training.npz" --aau "$old/aau" --road "$road/data" --cifar-training "$cifar/cifar102_split_train.npz" --cifar-development "$cifar/cifar102_split_dev.npz" --start "$weights/small_ordinary" --start "$weights/road_ordinary" --out "$work/weights"
python -B "$study/prepare_uav.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_view_20261205/uav-obb.zip' --out "$work/uav"
python -B "$study/prepare_uav.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_view_20261205/uav-obb.zip' --out "$work/uav_marked" --marked-targets --per-video 18
python -B "$study/prepare_kitti_view.py" --labels $kitti --out "$work/kitti"
python -B "$study/board_view.py" prepare --fixed "$detail/diagnostic" "$detail/fisheye" "$detail/road" --external "UAV=$work/uav" "UAV_marked=$work/uav_marked" "KITTI=$work/kitti" --cifar "$old/cifar102_official.npz" --out "$work/board"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_vehicle_view_30mhz -ImageTestPath "$work/board/inputs.npz" -ImageResults "$work/board/replay_selected.csv"
```
