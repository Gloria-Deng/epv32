# 新图源的猫狗与车辆识别

2026 年 12 月 5 日。六类 COCO 主体图加入训练，冻结两个候选后，使用五组既有图片及 512 张新取 Open Images 原图在 PYNQ-Z2 实测。新图均经过普通图片入口的中心裁剪及 10×10 缩放。默认和两个混源配置使用相同 FPGA 配置和实测 30.303 MHz。

## 独立图片实板

| 图源 | 张数 | 默认 | 上版混源 | 选定新版 | 同起点换背景对照 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方测试 | 10,000 | 6,140 | 6,166 | 6,235 | 6,214 |
| CIFAR-10.1 v6 | 2,000 | 966 | 976 | 976 | 983 |
| CIFAR-10.2 | 2,000 | 984 | 968 | 961 | 971 |
| STL-10 九类 | 7,200 | 3,609 | 3,726 | 3,747 | 3,731 |
| COCO 2017 六类主体裁图 | 269 | 89 | 96 | 99 | 99 |
| Open Images 四类原图 | 512 | 215 | 222 | 226 | 229 |
| 本批合计 | 21,981 | 12,003 | 12,154 | 12,244 | 12,227 |

| Open Images 类别 | 每类张数 | 默认 | 上版混源 | 选定新版 | 同起点换背景对照 |
|---|---:|---:|---:|---:|---:|
| 汽车 | 128 | 80 | 83 | 83 | 83 |
| 猫 | 128 | 51 | 54 | 56 | 59 |
| 狗 | 128 | 42 | 38 | 41 | 40 |
| 卡车 | 128 | 42 | 47 | 46 | 47 |

新版在首次使用的 Open Images 多认对 11 张（+2.15 个百分点），较上版混源多 4 张。狗较默认少 1 张，较上版混源多 3 张。CIFAR-10.2 较默认少认对 23 张，其中原本认对的卡车有 17 张变错，另纠正 1 张。变错的 17 张有 8 张改判为汽车，另外 9 张改判为其他类别。前次混源版、选定新版、换背景对照在这一图源的卡车分别认对 99、98、101 张，默认为 114 张。新权重随工程作为可选配置。来源汇总（board_by_source.csv） · 逐类与混淆（board_by_class.csv） · 新增逐图实板记录（board_per_image.zip） · 既有图源的两份原始对照（../image_conv2_20261205/board_per_image.zip）

按人工框在中心裁剪中的占比，将 Open Images 每类分为各 64 张的上下两半。占比较小的猫从 18 张正确升到 25 张，占比较大的猫从 33 降到 31 张。狗的较小组从 14 降到 13 张，较大组均为 28 张。卡车的较小组从 19 增到 23 张，较大组均为 23 张。

官方 CIFAR-10 上新版平均 **52,666.67 周期**（1.7380 ms），上版混源为 52,663.52 周期，默认优化内核为 52,812.17 周期。四组评估复用了完全相同的首遍分数和逐图复算决定。此次新增的两组全量输出与各自独立的整数参考逐图相同。新版完整输出（board_selected.txt） · 换背景完整输出（board_matched.txt）

## 训练与选择

- CIFAR-10 的 46,000 张训练及 4,000 张开发图沿用固定划分。STL-10 官方训练部分 3,600 张用于训练、900 张用于开发。加入 COCO 2017 官方训练部分的 1,920 张训练主体图与 450 张开发主体图，六类数量分别为每类 320 张和 75 张。两组合计 2,370 个图像编号不重叠，与此前用于实板评估的 COCO 2017 官方验证图也完全分开。COCO 训练与开发编号（coco_train_partitions.csv） · COCO 下载说明（https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm）
- 每个起点各训练一次原背景、一次随机背景，共四组。两组使用同样图像、同样类别序列和更新次数。随机背景只替换 COCO 样本中人工轮廓之外的像素，保留主体和轮廓外一像素。使用同一个 10×10 模型结构，保持首遍权重、复算次数及整数融合方式。随机背景方法借鉴了 Ghiasi 等用实例轮廓复用前景的做法。Copy-Paste 论文（https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_Segmentation_CVPR_2021_paper.html）
- 用 CIFAR-10、STL-10、COCO 开发图选出各来源相对已有配置的最小准确率变化最大的模型。选中上版混源权重起点、原背景训练、第 6 轮和 0.75 镜像分数系数。另冻结同一起点、第 6 轮、同系数的换背景对照。所选两组模型在三套开发图分别为 2,545 / 4,000、461 / 900、153 / 450 和 2,543 / 4,000、459 / 900、152 / 450。新来源实板测试是在固定以上选择之后才运行全部配置。已有配置的开发表现（controls.csv） · 四组训练对照（validation.csv） · 冻结配置（frozen.csv）
- Open Images 从其官方测试部分取汽车、猫、狗、卡车各 128 张，先依据人工框检查主体在中心裁剪中可见，再送入普通照片入口。按原始 Flickr 照片编号剔除与 COCO 训练及验证图片共用的源图。同一源图最多保留一次。实测 512 张的 153,600 个输入字节逐项与逐个上传原照片一致。原图编号和类别（open_images_manifest.csv） · Open Images 官方标注（https://storage.googleapis.com/openimages/web/download_v7.html） · CVDF 图像下载（https://github.com/cvdfoundation/open-images-dataset）

换背景对照在新 512 张上多认对 3 张，较选定模型猫多 3 张、狗少 1 张、卡车多 1 张。在相同四类的既有图源上，增减方向也因图源而异。这两次起点的结果支持加入真实来源图片，对是否长期使用背景替换仍需新的同批对照。

## 固件和运行命令

两遍现在可以各用分类头自己的右移位数。新版首遍用 7 位，镜像用 6 位。硬件沿用原重新量化指令。默认版和上版混源用同一位数，从源码重建的图像、普通短语音、连续语音及常驻固件逐字节一致。新版常驻固件 26,056 字节，片上可用栈 16,492 字节。生成分类头参数（../../../../02_验证与工具/flow/pynq_z2/build.py） · 应用各遍分类头（../../../../01_设计源码/sw/bench/board_demo.c）

```powershell
$report = '03_实验与结果/results/bench/image_robustness_20261205'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image_robustness_30mhz -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image_robustness_30mhz -ImageTestPath $images -ImageResults ./image_robustness.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageReplayBundle "$report/selected" -OutputDirectory 'E:/codexproject/epv32_robustness_repeat'
```

用 `02_验证与工具/tools/prepare_cifar_robust_sources.py coco` 准备 COCO 训练和开发图。用其 `open-images` 子命令读取官网测试框、类别表、测试图像清单和用于排除重图的 COCO 训练、验证标注。用 `02_验证与工具/tools/train_cifar_robust_replay.py` 从正式权重以 20261271、从上版混源以 20261272 训练，各运行一次无背景替换和一次 `--swap-background`。用 `02_验证与工具/tools/select_cifar_robust_replay.py` 读取四组开发结果并冻结两个待测配置。固定的整数模型随工程交付。数据准备（../../../../02_验证与工具/tools/prepare_cifar_robust_sources.py） · 训练（../../../../02_验证与工具/tools/train_cifar_robust_replay.py） · 配置选择（../../../../02_验证与工具/tools/select_cifar_robust_replay.py）

从独立目录解压并重建新版的五份固件，同包内逐字节一致。AutoTile 的 29 项检查通过。按每类 16 张在板上复验 10×10 与 8×8 均衡模式，10×10 的 64 张图与全量实板的分数、复算决定和板内周期逐项相同。普通图像和短 WAV 来回切换时重复图像分数一致。连续 WAV 的 25 个窗口与电脑复算的 300 个分类分数和 25 个触发决定一致。从解压目录复验的 10×10 结果（unpacked_images10.csv） · 从解压目录复验的 8×8 结果（unpacked_images8.csv）
