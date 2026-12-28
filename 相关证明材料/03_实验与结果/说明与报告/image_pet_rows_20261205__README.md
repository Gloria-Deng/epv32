# 猫狗联合训练与新图源实板复验

项目在 PYNQ-Z2 上以 30.303 MHz 运行。以车辆优先的 12×12 单遍权重为出发点，上一轮只重训猫类，在 25,525 张图上把 93 张原先分成狗的猫判对，同时把 68 张原先判对的狗分成猫。另有 7 张认对的汽车和 3 张认对的卡车改判为猫。该对照使用每张图的板端结果。

本次保留两层卷积、四区池化、分类层其他八类的权重和偏置以及共用的右移位数，同时重训猫、狗各 128 个分类权重、偏置和量化乘数。猫狗输出与其余八类最高分共同参与训练。正确的汽车和卡车在训练中多留 10 分以免受到猫狗参数的影响。用相同的训练设定对照有无额外的猫狗相互区分分差，最好的开发结果来自零额外分差。两套参数都在读取新图片的分类输出前定下。导出后的固件仍运行一次十类推理。训练程序（../../../../02_验证与工具/tools/train_cifar_pet_rows.py） · 四来源开发结果（development.csv） · 按类别设置分差的参考（https://arxiv.org/abs/2007.07314）

训练和选参沿用原来的 CIFAR-10、CIFAR-10.2、STL-10、COCO 划分。两组新增图片均只在实板复验阶段用于计算准确率。

- PASCAL VOC2007 官方测试的 835 张图，飞机、汽车、鸟、猫、狗、马各 120 张，船 115 张。每张仅包含一个共同类别。对非难例的最大目标裁取正方形，取样与参数选择分开。普通图片入口与批量入口生成相同的 360,720 个输入字节。VOC2007 没有卡车类别。文件编号与裁取范围（voc2007_manifest.csv） · 官方测试数据（https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/）
- CINIC-10 的 ImageNet 来源图，每类 128 张，从官方 train 部分抽取，工程训练从未使用 CINIC-10。排除前两次 CINIC-10 测试的 ImageNet 编号，并以缩小的原图和镜像检查与既有训练、开发及测试图的近似重复。文件编号（cinic_train_manifest.csv） · CINIC-10 原始数据（https://doi.org/10.7488/ds/2448）

## 实板分类与周期

比较对象为上版只重训猫类的 12×12 单遍固件。27,640 张逐项核对，其余八类分数一致，第一层卷积、第二层卷积、池化与分类三段周期一致。板内平均 51,545.53 周期，约 1.7010 ms，第 95 百分位 51,550 周期。常驻固件 22,040 字节，剩余栈 19,484 字节。FPGA 配置和 8×8 图像、普通语音、连续语音的三个独立固件逐字节相同。来源汇总（board_by_source.csv） · 类别汇总（board_by_class.csv） · 改判去向（board_changed_predictions.csv） · 本次四套逐图读数（board_per_image.zip）

| 图源 | 总认对 | 猫 | 狗 | 汽车 | 卡车 |
|---|---:|---:|---:|---:|---:|
| 新 VOC2007，835 张 | 367→386 | 44→59 | 28→41 | 64→64 | 无该类 |
| 新 CINIC-10，1,280 张 | 568→564 | 42→48 | 45→50 | 57→57 | 65→62 |
| CIFAR-10.2，2,000 张 | 986→967 | 72→89 | 114→123 | 101→100 | 121→121 |
| Oxford-IIIT Pet，600 张 | 266→324 | 136→176 | 130→148 | 无该类 | 无该类 |
| 所有 27,640 张 | 14,631→14,605 | 1,275→1,593 | 1,377→1,612 | 1,821→1,807 | 1,715→1,689 |

新图多认对 15 张，46 张改对、31 张改错。较最早车辆优先版，新图猫多 35 张、狗多 13 张。跨全部来源有 641 张改对、667 张改错，官方 CIFAR-10 由 5,972 降至 5,882。两组新图中，额外加 6 分的猫狗对照共认对 954 张，猫 107、狗 89、汽车 121、卡车 63。开发更好的零分差版共认对 950 张，猫 107、狗 91、汽车 121、卡车 62。通过可选档提供零分差版，保留按开发图作出的选择。

## 运行和复现

```powershell
$report = '03_实验与结果/results/bench/image_pet_rows_20261205'
$overlay = '03_实验与结果/results/pynq_z2/image_pet_rows_30mhz'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -ImageTestPath $pictures -ImageResults ./pets.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle "$report/selected" -WideConv2Tile three-rows -OutputDirectory 'E:/codexproject/epv32_pet_rows_repeat'
```

训练命令为 `python -B 02_验证与工具/tools/train_cifar_pet_rows.py --cifar $cifar --stl $stl --coco-train $cocoTrain --coco-dev $cocoDev --shift-train $shiftTrain --shift-dev $shiftDev --out $output`。数据路径见猫类重训（../image_cat_row_20261205/README.md）。用 `02_验证与工具/tools/prepare_voc_image_holdout.py` 读取 VOC2007 官方测试归档，用 `02_验证与工具/tools/prepare_cifar_shift.py cinic --split train` 准备新 CINIC-10 图片。两个脚本的 `--against` 使用所有既有图片和训练、开发来源。CINIC-10 的 `--exclude-manifest` 另外传入先前两批的图像编号。可用 汇总程序（summarize.py） 重算上表。参数 `--work` 指向解压本次逐图输出的目录。

独立解压后重建的五份固件逐字节一致。120 张新图再次上板，分数、分类和周期与整批一致。新档可在同一连接交替处理普通图片与短 WAV，连续 WAV 的 25 个窗口、300 个分数和 25 个触发决定与电脑复算一致。随包鹿图在猫狗档被判为猫，默认档判为鹿。AutoTile 现有 29 项验证均通过。解压目录运行情况（unpacked_board.txt） · 解压后默认档结果（unpacked_default_image.txt） · 120 张图的板上记录（unpacked_images.csv）
