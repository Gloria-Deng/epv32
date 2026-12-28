# 固定复算次数的图像分数加权与 STL-10 对照

## 选择方法

沿用 10×10 两组冻结权重、水平镜像和首遍分差不大于 10 的复算条件。正式配置用原权重镜像复算，原双权重配置用第二组权重镜像复算，分数按校准比例换回首遍单位再相加。新规则只在原双权重的两组分数间改变权重。

使用 CIFAR-10 官方训练集的既有固定划分。在训练组的 2,048 张校准图重新导出整数参数、还原两组分数量纲，并复核两种旧配置与所有新规则的复算次数。用留出的 4,000 张验证图选择规则。所有规则每张最多两遍且逐张与正式配置同遍数。额外算术限定为一次分支判断、十次以内的分数加倍；使用镜像分差时需额外找镜像最高和次高分，最多 18 次比较。分数加倍可由加法完成。

考虑三个权重档，按 `(首遍, 镜像)` 分别为 `(2,1)`、`(1,1)` 和 `(1,2)`。每种规则在判断为真或为假时选两种不同的权重档。验证两个判断：首遍分差不大于 `0,2,4,6,8` 中的一个，或镜像分差减首遍分差不小于 `0,4,8` 中的一个。镜像分差从完成量纲换算后的整数分数得到。按 4,000 张验证图的正确数从高到低选择动态规则，同分依次取首遍分差规则、列表靠前的阈值和靠近等权的权重档，确切次序由脚本给定。另列单遍、正式复算、原双权重及两个固定加权对照。新规则比验证集上最好的对照多认对至少 12 张时，才推荐进一步尝试板上实现。

冻结之后，在 STL-10 官方测试部分做跨来源评估。CIFAR-10 官方测试、CIFAR-10.1 v6 和 CIFAR-10.2 均为工程此前见过的回顾数据。

## 验证集选定规则

2,048 张校准图均复算 1,135 张，4,000 张验证图均复算 2,152 张。重新导出的模型参数与原权重一致，两套分数的量纲分别为 `0.10698772790176266` 和 `0.1945717768747301`。记首遍十类整数分数为 `A`，第二组权重计算镜像得到 `R`，并令 `B = (119186 * R + 32768) >> 16`，右移结果按向下取整。若 `B` 的第一与第二名分差大于或等于 `A` 的相同分差，取 `A + 2B` 中最高分，否则取 `2A + B` 中最高分。同分取类别编号最小的一类。触发复算的验证图有 1,694 张使用 `A + 2B`，458 张使用 `2A + B`。记录中的权重编号 `0`、`1`、`2` 按顺序对应 `A + B`、`2A + B`、`A + 2B`，`-1` 表示单遍。用相同训练数据另行执行选择，三份验证结果逐行一致。冻结规则（rule.csv） · 全部动态规则（validation_rules.csv） · 对照（validation_controls.csv）

| 单遍 | 正式复算 | 原双权重复算 | 固定首遍加倍 | 固定镜像加倍 | 冻结动态规则 |
|---:|---:|---:|---:|---:|---:|
| 2,440 | 2,494 | 2,543 | 2,530 | 2,531 | 2,548 |

动态规则只比原双权重多认对 5 张，低于事先设定的 12 张。保留为对照实验。

## 新来源和回顾结果

STL-10 的 8,000 张带标签测试图来自 ImageNet，原图为 96×96 彩色图。仅获取测试图、测试标签和类别名。两个二进制文件与 Torchvision 维护的发布值一致。原字节按红、绿、蓝分面，各面按列存放，从 `通道×96×96 + 列×96 + 行` 的位置独立抽取每张图的三个非对角像素，核对到 RGB 数组。按类别名将 `car` 映射到 `automobile`，剔除 800 张 `monkey`，保留其余九类各 800 张以及原序号，标签沿用 CIFAR 编号。模型保留十路输出，预测为 `frog` 计错。Stanford 数据说明（https://cs.stanford.edu/~acoates/stl10/） · 测试文件镜像（https://rcdata.nau.edu/genomic-ml/cv-same-other-paper/data_Classif/STL10/stl10_binary/） · Torchvision STL-10 读取实现（https://github.com/pytorch/vision/blob/main/torchvision/datasets/stl10.py）

用普通图片入口的 `ImageOps.fit` 与 Lanczos 把 96×96 图缩为 32×32，现有批量入口再做 10×10 面积缩放与有符号八位量化。每张源图另外编码成普通 96×96 PNG，经项目上传入口转换，全部 **2,160,000 个输入字节**与批量入口一致。下表为固定 CIFAR 模型的跨来源与历史回顾，各复算配置在同一来源逐张使用相同输入、相同首遍分数和相同次数。每格为正确张数。逐类、改对和改错汇总（test_summary.csv） · STL-10 逐图结果（stl10-test-cifar9_images.csv）

| 图像来源 | 张数 | 单遍 | 正式复算 | 原双权重 | 冻结动态 | 各版复算数 |
|---|---:|---:|---:|---:|---:|---:|
| STL-10 九类，首次使用 | 7,200 | 3,520 | 3,609 | **3,670** | 3,654 | 4,242 |
| CIFAR-10 官方测试，回顾 | 10,000 | 5,943 | 6,140 | **6,235** | 6,200 | 5,437 |
| CIFAR-10.1 v6，回顾 | 2,000 | 932 | 966 | **980** | **980** | 1,259 |
| CIFAR-10.2，回顾 | 2,000 | 956 | **984** | 963 | 964 | 1,254 |

STL-10 上原双权重比正式多认对 61 张，由 459 张改对和 398 张改错组成。汽车多认对 28 张，卡车少认对 11 张，卡车从 373 降为 362 张。动态规则相对原双权重改对 41 张、改错 57 张，在卡车类仍为 362 张。正式、原双权重和动态三种方法判为 `frog` 的分别有 520、476、494 张，这些预测都计错。

此前 CIFAR-10.2 的卡车，正式、原双权重和动态规则分别认对 114、96、98 张。曾被原双权重从卡车改判为汽车的 11 张中，动态规则把 505 号判回卡车，其余 10 张仍判为汽车。新来源总体支持继续保留原双权重作为可选配置，动态规则的表现不足以替代它。CIFAR-10 逐图（cifar10-test_images.csv） · CIFAR-10.1 逐图（cifar10.1_v6_images.csv） · CIFAR-10.2 逐图（cifar102_test_images.csv）

### 实板核对

正式和原双权重配置都在 30.303 MHz 的 PYNQ-Z2 上跑完 7,200 张 STL-10 图，各复算 4,242 张。首遍、镜像、最终十类分数和复算决定逐图与电脑计算一致。正式配置平均板内 55,696.68 周期（1.8380 ms），原双权重为 55,482.69 周期（1.8309 ms）。队列大小为 32 时，这两次整批请求分别用时 26.169 秒和 26.962 秒。动态规则在电脑上读取原双权重的实板分数再加权，3,654 张正确，逐图与电脑直接推理一致。逐类实板核对（stl10-test-cifar9_board_summary.csv） · 正式实板逐图（../system_delivery_20261204/stl_default.csv） · 双权重实板逐图（../system_delivery_20261204/stl_replay.csv） · 正式用时（../system_delivery_20261204/stl_default.txt） · 双权重用时（../system_delivery_20261204/stl_replay.txt）

三套 CIFAR 历史实板结果也逐图核对了首遍、镜像、最终十类分数和复算决定。冻结规则用实板分数重算后，逐图与直接在电脑计算一致。CIFAR-10 板端核对（cifar10-test_board_summary.csv） · CIFAR-10.1 板端核对（cifar10.1_v6_board_summary.csv） · CIFAR-10.2 板端核对（cifar102_test_board_summary.csv）

## 复跑

在工程根目录运行。`$data` 保存三个 STL-10 原文件和批量输入。本地原始数据不随代码打包。

```powershell
$data = 'G:/我的云端硬盘/CIE高校/01_复现数据/图像与语音补充/epv32_image_transfer_20261204'
python -B 02_验证与工具/tools/eval_cifar_image_transfer.py --train $train
python -B 02_验证与工具/tools/eval_cifar_image_transfer.py --test "$data/stl10-test-cifar9.npz" $official $cifar101 $cifar102
```

`$train` 与 `$official` 为 CIFAR-10 官方训练和测试 Parquet，`$cifar101` 为与标签文件相邻的 `cifar10.1_v6_data.npy`，`$cifar102` 为作者的 `cifar102_test.npz`。脚本默认将验证和评估结果写入本目录，使用 `--out` 可另选写入位置。CIFAR-10.1 数据（https://github.com/modestyachts/CIFAR-10.1） · CIFAR-10.2 数据（https://github.com/modestyachts/cifar-10.2）

两种配置使用现有实板入口。最后一条读取实板分数，逐图与电脑参考对照并计算动态规则。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced `
  -ImageTestPath "$data/stl10-test-cifar9.npz" -ImageResults $releaseCapture
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image_replay_30mhz `
  -ImageTestPath "$data/stl10-test-cifar9.npz" -ImageResults $dualCapture
python -B 02_验证与工具/tools/eval_cifar_image_transfer.py --board "$data/stl10-test-cifar9.npz" $releaseCapture $dualCapture
```
