# 在固定卷积上重训猫类参数

2026 年 12 月 5 日。上一轮车辆优先的 12×12 模型在 CIFAR-10.2 卡车认对 121 / 200 张，猫认对 55 / 200 张。以车辆优先版和上版混源 12×12 分别为起点，保留各自的两层卷积与四区池化，在板端同样的 128 个整数特征上分别重训猫类参数。

## 参数和数据

调整内容为分类头中猫类的 128 个整数权重、偏置和重新量化乘数，两层卷积、其余九类的参数以及共用的右移位数直接取自各自原模型。训练以每图最高的其他类别整数分数作为比较对象，增加对原本认对的狗、汽车和卡车的损失权重。另测只把猫类偏置提高约 2 个分数单位的对照。候选从四组开发图选择，选择之后才运行独立测试。板上仍执行一次完整的十类 12×12 网络。训练代码（../../../../02_验证与工具/tools/train_cifar_cat_row.py） · 分类与特征分开训练的参考（https://arxiv.org/abs/1910.09217）

训练使用 CIFAR-10 的 46,000 张、CIFAR-10.2 训练部分的 8,000 张、STL-10 的 3,600 张和 COCO 的 1,920 张图。四组开发分别为 4,000、2,000、900、450 张。猫参数学习的候选重算各自的整数权重和乘数，直接统计整数分数的分类结果。车辆版所选候选在 CIFAR-10.2 开发图上，猫 69→82、狗 105→101、卡车保持 123 张。相近幅度的偏置对照分别为 84、96、123 张。冻结配置（selection.csv） · 车辆起点开发结果（vehicle_development.csv） · 混源起点开发结果（mixed_development.csv）

加入两组从未用于模型训练和选择的图。CINIC-10 从 ImageNet 来源的官方验证部分抽十类各 128 张，排除以前测试的 CINIC 图像编号，按裁剪后的图和镜像相似度筛掉与既有图片极相似的候选。Oxford-IIIT Pet 从官方测试标注中抽猫狗各 300 张，各物种内按品种配额取图。正常图片入口与批量入口在两组图上总计 812,160 个 12×12 输入字节逐项相同。两组图均以完整十类输出计分。CINIC-10 图像编号（cinic_validation_manifest.csv） · Oxford 图像编号（oxford_manifest.csv） · CINIC-10 原始数据（https://doi.org/10.7488/ds/2448） · Oxford 官方数据（https://www.robots.ox.ac.uk/~vgg/data/pets/）

## PYNQ-Z2 实板结果

本表为车辆版同等 12×12 单遍计算下的逐图比较。前八组沿用原图，后两组此前未用于评估。车辆版重训后合计多认对 31 张，其中 201 张改对、170 张改错。十组猫图认对数都增加，合计多 199 张。狗少 67 张、汽车少 7 张、卡车少 3 张。完整来源结果（board_by_source.csv） · 按类别及误判去向（board_by_class.csv） · 本次逐图输出（board_per_image.zip）

| 图源 | 两版总认对 | 猫 | 狗 | 汽车 | 卡车 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方，10,000 张 | 5,975→5,972 | 382→444 | 545→524 | 652→652 | 709→708 |
| CIFAR-10.1，2,000 张 | 948→953 | 67→83 | 94→92 | 73→72 | 123→123 |
| CIFAR-10.2，2,000 张 | 985→986 | 55→72 | 117→114 | 104→101 | 121→121 |
| STL-10，7,200 张 | 3,846→3,857 | 214→271 | 284→262 | 586→585 | 446→444 |
| COCO，269 张 | 104→107 | 12→16 | 15→15 | 20→20 | 15→15 |
| Open Images 测试，512 张 | 218→223 | 38→46 | 47→44 | 85→85 | 48→48 |
| Open Images 验证，384 张 | 197→195 | 35→38 | 43→38 | 64→64 | 55→55 |
| CINIC-10 测试，1,280 张 | 590→591 | 33→43 | 49→44 | 66→66 | 70→70 |
| 新 CINIC-10 验证，1,280 张 | 544→546 | 31→40 | 42→41 | 57→55 | 66→66 |
| 新 Oxford-IIIT Pet，600 张 | 258→266 | 123→136 | 135→130 | 未抽取 | 未抽取 |

同一车辆版把猫类偏置提高约 2 分，CIFAR-10.2 总正确数保持 985，猫认对 73、狗认对 111、卡车认对 121。Oxford 认对 270 张，猫 142、狗 128。相较偏置对照，重训在 CIFAR-10.2 和 Oxford 各多保住 3 张、2 张狗图。两组各少认对 1 张、6 张猫图。混源起点重训后，Oxford 从 277 增至 282，猫从 140 增至 144，狗从 137 增至 138。CIFAR-10.2 则为 951 张、卡车 104 张。随包可选项采用车辆起点以照顾 CIFAR-10.2 的车辆表现。混源起点提供权重供单独构建。偏置对照（bias_comparison.csv）

实测板上频率 30.303 MHz。25,525 张图的两层卷积与池化分类周期逐图一致，除猫以外九类分数逐图一致。车辆版从板内程序入口到返回结果的平均周期由 51,545.56 变为 51,545.58，两版均为 1.7010 ms。固件为 22,040 字节，剩余栈 19,484 字节。此前已进入默认 10×10 程序的卷积优化在固定原权重下每遍少 780 周期，CIFAR-10 官方集含镜像每张平均少 1,253 周期。卷积实测与读数构成（../image_conv2_20261205/README.md） · 车辆版完整板上输出（board_vehicle_learned.txt）

## 运行与复验

从源码或解压目录运行，可用 `-CredentialPath` 指向本机现有配置。

```powershell
$report = '03_实验与结果/results/bench/image_cat_row_20261205'
$overlay = '03_实验与结果/results/pynq_z2/image_cat_row_30mhz'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -ImageTestPath $images -ImageResults ./image_results.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle "$report/vehicle_learned" -WideConv2Tile three-rows -OutputDirectory 'E:/codexproject/epv32_repeat_cat_row'
```

从独立解压目录构建的五份固件与随包版本逐字节一致。AutoTile 现有 29 项检查全部通过。CINIC-10 和 Oxford 共 120 张重新上板，分数、推理次数和周期与整批结果逐项相同。在同一连接交替提交图片、短 WAV 和同一张图，两次图片分数与周期一致。连续 WAV 的 25 个窗口、300 个分数和 25 个触发决定均与电脑复算一致。解压目录实板输出（unpacked_board.txt） · 抽查的逐图结果（unpacked_sample.csv）

复跑时用 `02_验证与工具/tools/prepare_cifar_shift.py cinic --split validation` 准备 CINIC-10 验证图，用 `02_验证与工具/tools/prepare_cat_holdout.py` 检查 Oxford 测试图和官方物种标注。用 `02_验证与工具/tools/train_cifar_cat_row.py` 读取上述训练与开发数据。在构建命令的 `-ImageHighBundle` 指定 `vehicle_learned`、`mixed_learned` 或 `vehicle_bias`，用 `-WideConv2Tile three-rows` 构建。以 `-HighResolution -SinglePass` 运行所生成的硬件目录。训练数据的位置沿用车辆跨图源复验（../image_cifar102_adaptation_20261205/README.md）和混源训练（../image_robustness_20261205/README.md）。
