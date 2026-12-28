# 只在易混类别复算两项分类分数

PYNQ-Z2 使用 30.303 MHz，四区池化后继续用同一组 128 个整数特征。上一版直接替换猫狗参数，在 27,640 张图中把原本认对的 158 张鸟、120 张鹿、92 张蛙、122 张马改判为猫或狗。车辆少认对 40 张。两个主要改法都使用冻结的图像卷积与原本十类结果。上一版逐图改判（../image_pet_rows_20261205/board_changed_predictions.csv）

先比较两种只允许猫与狗互换的整数线性分类器。第一种使用原有的 128 个特征，第二种从第二层卷积中央 2×2 增加一组 16 通道最大值。四组开发图中，两种方法最多各净增 1 张，按图源和类别平衡后的结果均未达到采用条件。把猫狗共同得分的变化与两者分差的变化分别插值，满足各来源保护条件的配置同样没有实质收益。以上三项作为开发对照保留。只调猫狗的训练（../../../../02_验证与工具/tools/train_cifar_pet_refiner.py） · 分类权重插值（../../../../02_验证与工具/tools/select_cifar_pet_balance.py）

进入实板的是按首选类别触发的候选。原首选为蛙或马时，如果它的分数至多领先原猫狗最高分 4 分，才在已完成的池化结果上重算两项宠物分数。只有新分数超过原首选 4 分才接受。所有已有的猫狗首选以及车辆首选保持原分类。复算使用同一组 128 个 INT8 特征，每个类别八条 `VDOT8`，两个类别在每个位置共用激活读取。一条 `VREQ4` 完成两项的整数重量化。早返回版本先比较候选类别的分数和原猫狗分数，满足条件才计算完整的首选类别。实板分类代码（../../../../01_设计源码/sw/bench/board_demo.c） · 候选选择程序（../../../../02_验证与工具/tools/select_cifar_pet_amendment.py） · 分层分类参考（https://arxiv.org/abs/1410.0736）

四组开发图共 7,350 张，固定条件后纠正 13 张、改错 8 张。新增 CIFARNet 的公开 10,000 张测试图未参与训练或选参。图像从 64×64 转到正常入口的 32×32，用普通上传路径抽核板端输入。与训练、开发和既有测试图比较后，从 CIFARNet 排除 138 张近似重复或精确重复图，剩余 9,862 张。CIFARNet 作者从 ImageNet-21K 取图并映射到相同十类。验证报告单列新来源。CIFARNet 图像编号（cifarnet_rows.csv） · 数据及类别映射（https://huggingface.co/datasets/EleutherAI/cifarnet）

## 实板结果和采用决定

37,502 张同图逐项对照。原猫类版认对 19,324 张，上一版猫狗联合训练认对 19,275 张，本次认对 19,330 张。两次条件复算的全部分类分数和第一、第二层卷积周期逐项一致。条件复算运行 739 次，占 1.97%，最终改判 210 张，其中 62 张改对、56 张改错。所有原首选猫、狗或车辆的图保留原分类。按来源结果（board_by_source.csv） · 逐类结果（board_by_class.csv） · 板上逐图输出（board_per_image.zip）

| 范围 | 原猫类版 | 上一版猫狗联合训练 | 条件复算 |
|---|---:|---:|---:|
| 新 CIFARNet，总正确数 / 9,862 | 4,693 | 4,670 | 4,689 |
| 新 CIFARNet，汽车 / 1,008 | 482 | 476 | 482 |
| 新 CIFARNet，猫 / 944 | 302 | 419 | 310 |
| 新 CIFARNet，狗 / 1,051 | 327 | 418 | 335 |
| 新 CIFARNet，卡车 / 948 | 505 | 494 | 505 |
| 新 CIFARNet，蛙 / 977 | 532 | 471 | 524 |
| 新 CIFARNet，马 / 1,036 | 534 | 486 | 522 |
| CIFAR-10 官方，总正确数 / 10,000 | 5,972 | 5,882 | 5,974 |
| 全部，总正确数 / 37,502 | 19,324 | 19,275 | 19,330 |

新来源猫狗各多认对 8 张，蛙和马合计少认对 20 张。条件复算作为可复现的实验提供。赛用默认档继续采用原先固定权重优化的第二层卷积。

| 同一批 37,502 张 | 平均周期 | 第 95 百分位周期 |
|---|---:|---:|
| 原猫类版 12×12 单遍 | 51,545.59 | 51,550 |
| 条件复算，先扫描十类 | 51,687.24 | 51,695 |
| 条件复算，提前跳过低相关图片 | 51,597.80 | 51,712 |

提前返回每张平均少 89.43 周期，较无复算的猫类版仍增加 52.21 周期，约 0.10%。739 张执行专用分类的图平均增加 436.20 周期，其余图平均增加 44.49 周期。无需修改 FPGA 配置。常驻固件 22,668 字节，比原猫类版增加 628 字节，剩余栈 18,852 字节。

## 运行和复现

```powershell
$report = '03_实验与结果/results/bench/image_pet_amendment_20261205'
$overlay = '03_实验与结果/results/pynq_z2/image_pet_amendment_30mhz'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $overlay -ImageTestPath $images -ImageResults ./images.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle "$report/selected" -WideConv2Tile three-rows -OutputDirectory 'E:/codexproject/epv32_amendment_repeat'
```

从独立目录运行时，以 `-CredentialPath` 指向已有的板卡登录配置。用 `02_验证与工具/tools/prepare_cifarnet_holdout.py` 读取 CIFARNet 的公开测试部分，`--against` 指向过去使用的图像。用 `02_验证与工具/tools/select_cifar_pet_amendment.py` 读取与猫狗联合训练（../image_pet_rows_20261205/README.md）相同的开发数据。用 汇总程序（compare_board.py） 对本轮逐图输出及前轮的同图输出重算表格。

从解压目录分别重建正式档与本次实验，每档的五份固件与各自随包版本逐字节一致。120 张新图再次上板，分数、推理次数与周期均与整批结果一致。同一连接中交替提交图片、短 WAV 与同一张图片，两次图像分数和周期一致。连续录音的 25 个窗口、300 个分数及 25 个触发判断与电脑复算一致。解压后的实板结果（unpacked_board.txt） · 120 张图的逐图结果（unpacked_board.csv）
