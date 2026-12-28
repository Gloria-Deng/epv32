# CIFAR-10.2 车辆训练与实板复验

2026 年 12 月 5 日。PYNQ-Z2 以实测 30.303 MHz 运行同一份 FPGA 配置。优先卡车的 12×12 单遍模型在 CIFAR-10.2 官方测试认对 985 / 2,000 张、卡车 121 / 200 张。默认 10×10 均衡档为 984 / 2,000、卡车 114 / 200。上版 12×12 单遍为 948 / 2,000、卡车 104 / 200。

## 八个图源

| 图源 | 张数 | 默认 10×10 | 上版 10×10 混源 | 上版 12×12 | 本次优先卡车 | 本次按各来源选权重 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 官方 | 10,000 | 6,140 | 6,235 | 6,072 | 5,975 | 6,053 |
| CIFAR-10.1 | 2,000 | 966 | 976 | 968 | 948 | 953 |
| CIFAR-10.2 | 2,000 | 984 | 961 | 948 | 985 | 961 |
| STL-10 九类 | 7,200 | 3,609 | 3,747 | 3,924 | 3,846 | 3,812 |
| COCO 六类裁图 | 269 | 89 | 99 | 98 | 104 | 98 |
| Open Images 测试部分 | 512 | 215 | 226 | 235 | 218 | 221 |
| Open Images 验证部分 | 384 | 185 | 199 | 200 | 197 | 183 |
| 新增 CINIC-10 的 ImageNet 子集 | 1,280 | 596 | 596 | 591 | 590 | 582 |

CIFAR-10.2 上，相对上版 12×12，汽车 103→104、狗 92→117、卡车 104→121，猫 80→55。相对默认 10×10，卡车改判为汽车的张数由 56 减到 41。新的 CINIC-10 图每类 128 张，相对默认版，卡车 61→70、狗 43→49、猫 45→33、汽车 71→66。车辆权重随包作可选配置。完整来源对照（board_by_source.csv） · 逐类实板结果与混淆（board_by_class.csv） · 逐图输出（board_per_image.zip）

## 新训练图与权重插值各贡献多少

| CIFAR-10.2 官方测试 | 所有 2,000 张认对 | 卡车 200 张认对 | 汽车 200 张认对 | 猫 200 张认对 | 狗 200 张认对 |
|---|---:|---:|---:|---:|---:|
| 同一起点的原 12×12 | 973 | 113 | 105 | 66 | 109 |
| 原数据继续训练，再按相同比例插值 | 971 | 116 | 101 | 54 | 113 |
| 加入新图，使用训练后的整套权重 | 994 | 114 | 114 | 56 | 117 |
| 加入新图，按 0.75 插值 | 985 | 121 | 104 | 55 | 117 |

在同一起点、相同插值比例下，加入新训练来源较原数据训练多认对 14 张、卡车多 5 张。在同一次新增数据训练中，插值较直接使用训练后的权重多认对 7 张卡车，整套测试少认对 9 张。另一个以各来源整体表现为准选出的模型使用比例 1.0，在上表多个图源的狗类退步更明显。新来源、插值和同起点的完整对照（vehicle_ablations.csv）

在官方测试中，优先卡车版每张平均 51,545.27 周期（1.7010 ms），默认 10×10 均衡档每张 55,732.13 周期（1.8392 ms），平均省 4,187 周期。插值、批归一化重算和整数导出都在构建前完成。实板每张均为一次 12×12 推理。

## 数据划分与配置选择

1. 作者的 CIFAR-10.2 文件有独立的 10,000 张训练图与 2,000 张官方测试图。使用原始 Tiny Images 图号和原图像素核对两部分，未发现重叠。将 10,000 张按类别拆成 8,000 张训练、2,000 张开发。两套 12×12 起点各做一次配对，保持来源抽样比例、步数、模型结构和目标类别分布。对照使用额外采样的 CIFAR-10 训练图，另一组在相同位置使用 CIFAR-10.2 训练图。作者数据（https://github.com/modestyachts/cifar-10.2） · 训练与开发图号（cifar102_partitions.csv）
2. 每套的第 3 和第 6 轮各尝试 0.25、0.5、0.75、1.0 的权重插值。两段卷积和四区分类器仍只导出同一套权重。批归一化与量化使用固定的 1,536 张 CIFAR-10 训练图和 512 张 CIFAR-10.2 训练图。以四个开发来源最低准确率变化选一份，以 CIFAR-10.2 开发卡车正确张数优先再选一份。两种模式和对应权重在读取所有官方测试与独立 CINIC-10 结果之前固定。优先卡车配置为正式起点的第 3 轮和 0.75，开发集卡车 106→123。此做法借鉴 WiSE-FT 的单模型权重插值。开发记录（development.csv） · 冻结设置（selection.csv） · WiSE-FT 论文（https://openaccess.thecvf.com/content/CVPR2022/html/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.html）
3. CINIC-10 只抽测试部分中来自 ImageNet 的文件，每类 128 张。混入 CIFAR-10 的文件全部排除。另以缩小后的原图和镜像计算相似度，筛掉与既有训练和评估资料极相似的候选图。用官方归档逐图核对所抽 1,280 张的 RGB 像素，全部一致，正常图片入口和批量入口也产生完全相同的 552,960 个 12×12 输入字节。所选原图编号（cinic_imagenet_manifest.csv） · 官方归档核对（cinic_source_comparison.txt） · CINIC-10 原始数据（https://doi.org/10.7488/ds/2448）

## 正常入口与构建

```powershell
$report = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_cifar102_30mhz -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_cifar102_30mhz -ImageTestPath $images -ImageResults ./images_cifar102.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle "$report/vehicle_selected" -WideConv2Tile three-rows -OutputDirectory 'E:/codexproject/epv32_repeat_cifar102'
```

`02_验证与工具/tools/prepare_cifar_shift.py cifar102` 读取作者提供的训练文件和官方测试文件并生成分组。用其 `cinic` 子命令从官方归档或同一测试部分的 Parquet 读取 ImageNet 源图。用 `02_验证与工具/tools/train_cifar_robust_replay.py --single-size 12 --cifar102-dev` 分别对正式起点种子 20261293、混源起点种子 20261294 各训练一次。加 `--cifar102-train` 时使用补充的训练图。用 `02_验证与工具/tools/select_cifar_shift.py` 读取四组训练输出并导出同权重格式。完整起点在 12×12 实板验收（../image_resolution_20261205/README.md），COCO 与 STL-10 数据路径和划分见独立图源复验（../image_robustness_20261205/README.md）。

在独立目录解压并重建五份固件，结果与包内逐字节一致。AutoTile 的 29 项现有检查全部通过。每类复跑 12 张 CINIC-10 图，120 张的分类分数、推理次数和板内周期均与整批结果逐项相同。同一连接中交替提交图片和短 WAV，两次图片结果一致。连续 WAV 的 25 个窗口、300 个分类分数和 25 个触发决定与电脑复算一致。解压目录的实板输出（unpacked_cinic.csv）
