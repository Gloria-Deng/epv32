# 猫、狗、蛙和马的易混对照

## 误判和新训练数据

在上一轮 9,862 张 CIFARNet 独立图片中，20 张原本认对的蛙和马被改错。12 张马变成狗，6 张蛙变成猫，2 张蛙变成狗。15 张原始领先分仅为 1，其余 5 张领先 2 或 3。复算后的猫狗反而领先 5 至 8 分。这个结果来自逐张比较原十类分数与复算后分数。20 张错误的逐图分数（previous_false_flips.csv）

增补 CIFARNet 官方训练分片中的 9,600 张训练图和 2,400 张开发图，每类分别 960 张、240 张。用缩小后的原图与镜像排除和已测图片近似重复的样本，再排除横跨新训练与开发两部分的近似重复图。CIFARNet 已验收的 9,862 张测试图没有用于本次训练或选参。此外，从公开的 ImageNetV2 matched-frequency 选取映射到项目类别的图片，按同一方法比较新旧训练图与此前测试集。留出 630 张再次独立测量，其中猫 50 张、狗 180 张、蛙 30 张、马 10 张、汽车 70 张、卡车 60 张。ImageNetV2 这一小组的类别数不相等，特别是马样本较少。CIFARNet 数据说明（https://huggingface.co/datasets/EleutherAI/cifarnet） · ImageNetV2（https://imagenetv2.org/） · 训练与开发编号（cifarnet_partition.csv） · 独立图编号（imagenetv2_samples.csv）

## 分类方法

- 冻结两层卷积和六类输出，只重训猫、狗、蛙、马四类。尝试了按来源平衡样本、加大易混图的权重和保留原正确预测的分差。所有候选都用真实 INT8 结果比较。在五组开发图中，四类整体重训没有达到采用条件。四类训练程序（../../../../02_验证与工具/tools/train_cifar_animal_rows.py） · 开发比较（development_rows.csv）
- 分别训练六组两类比较。每组只用相应的真实类别训练，增加原本位居前两名、且分差小的样本权重。按五个开发来源的总准确率、重点类别和车辆表现选择，得到猫与狗、猫与蛙、狗与蛙、狗与马四组。其它两组没有用到板端。标准十类权重保持相同。仅当前两名正好是其中一组且满足分差时，使用四区池化结果执行最多八条 `VDOT8`，然后按比较结果交换前两名的分数。汽车、卡车、鸟等不在这四组中的类别不会改变预测名次的第一位。两类训练程序（../../../../02_验证与工具/tools/train_cifar_animal_pairs.py） · 六组开发比较（development_pairs.csv） · 端侧实现（../../../../01_设计源码/sw/bench/board_demo.c）

## 独立实板结果与权重选择

直接重训四类与两组端到端重训都没有超过原猫类权重的开发得分。端到端两组使用同一批训练图片、相同采样顺序、相同 12×12 结构和训练长度。重点训练组增加真实动物易混图的损失；比较组使用普通分类损失，两组都参考原权重的十类分数，并提高原来认对车辆的保留权重。端到端训练程序（../../../../02_验证与工具/tools/train_cifar_animal_backbone.py） · 五组开发结果（end_to_end_development.csv） · 固定表示与分类器重训（https://arxiv.org/abs/1910.09217）

| 图源 | 原猫类权重 | 猫狗联合重训 | 上轮条件复算 | 本轮两两比较 |
|---|---:|---:|---:|---:|
| CIFARNet 9,862 张 | 4,693 | 4,670 | 4,689 | 4,689 |
| 新 ImageNetV2 630 张 | 265 | 271 | 265 | 265 |
| 全部 38,132 张 | 19,589 | 19,546 | 19,595 | 19,581 |

两两比较在 2,297 张图片上执行，改判 120 张，34 张改对、42 张改错。两层卷积周期、十类分数排序后的数值以及原领先分逐图一致。汽车与卡车正确数分别保持 2,341 和 2,254。CIFARNet 的蛙、马较上一轮条件复算各恢复 7 张和 8 张，猫、狗分别少认对 6 张和 9 张，新 ImageNetV2 没有净增益。平均周期从 51,545.60 增至 51,635.06。因此这套权重和固件只提供复现实验，仍使用原权重作为赛用配置。按来源对比（board_by_source.csv） · 逐类结果（board_by_class.csv） · 改判方向（changed_predictions.csv） · 实板逐图输出（board_per_image.zip）

## 分类层访存优化

在同一套权重上，先让七个池化输入向量常驻寄存器，为十类计算前七项点积。随后载入最后一个输入向量，为十类补齐最后一项。每遍分类器读取池化输入的 `LVB` 从 26 次减至 8 次，少读 288 字节。80 条 `VDOT8` 和全部权重读取次数相同。变化只发生在池化后的分类层，80 项点积和重量化规则未变。其余开销包括写回再累加十个部分结果。分类器代码（../../../../01_设计源码/sw/bench/board_demo.c）

默认 10×10 均衡档在同一批 CIFAR-10 官方 10,000 张图上验证。全部分数、判定、两层卷积周期及 5,437 次镜像复算选择逐张一致。

| 测量 | 原实现 | 优化实现 | 节省 |
|---|---:|---:|---:|
| 每遍池化与分类周期 | 2,612 | 2,573 | 39 |
| 每张平均整网周期 | 52,812.17 | 52,751.97 | 60.20 |
| 第 95 百分位周期 | 68,812 | 68,734 | 78 |
| 固件字节数 | 21,196 | 21,220 | 增加 24 |
| 剩余栈字节数 | 21,348 | 21,324 | 减少 24 |

12×12 单遍档在 38,132 张上同样逐项一致，认对 19,589 张。池化与分类从 3,859 降到 3,820 周期，每张整网平均从 51,545.60 降到 51,506.60 周期，第 95 百分位从 51,550 降到 51,511 周期。软件改动复用原 FPGA 配置，8×8 图像、单条语音和连续语音固件逐字节一致。周期逐项汇总（classifier_timing.csv） · 原始板端读数（classifier_per_image.zip）

## 运行与复现

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $images -ImageResults ./images.csv
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory '03_实验与结果/results/pynq_z2/image_classifier_reuse12_30mhz' -ImageTestPath $images -ImageResults ./images12.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput -OutputDirectory 'E:/codexproject/epv32_classifier_repeat'
```

第一条命令默认选择复用分类输入的 10×10 固件。指定 `-OverlayDirectory 03_实验与结果/results/pynq_z2/release_30mhz` 可复现原对照。12×12 重建时加 `-ImageHighBundle 03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned`。复现两两比较时选 `03_实验与结果/results/pynq_z2/image_animal_pairs_30mhz`，并使用 12×12 单遍入口。用 分类层对照脚本（compare_classifier.py） 和 两两比较脚本（compare_pairs.py） 可从同批逐图结果重算汇总。

从独立解压目录分别重建 10×10 和 12×12，每档的五份固件与各自的随包固件逐字节一致。每档另抽 120 张实板复跑，全部分类分数、推理次数、各层周期和整网周期与原记录一致。默认 10×10 同一连接中交替提交图片、短 WAV 和同一张图片，两次图像结果一致。连续录音的 25 个窗口、300 个分数与 25 个触发判断均与电脑端逐项相同。已有的 29 项 AutoTile 测试通过。默认入口复跑（unpacked_official.txt） · 12×12 复跑（unpacked_12.txt）
