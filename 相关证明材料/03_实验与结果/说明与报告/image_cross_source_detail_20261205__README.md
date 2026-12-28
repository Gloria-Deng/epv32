# 跨图源误判与第二层卷积提速

PYNQ-Z2 以 30.303 MHz 运行。默认 10×10 均衡档固定权重，CIFAR-10 官方 10,000 张仍认对 6,140 张。第二层每遍省 240 周期，整网含镜像每张平均省 370.49 周期。12×12 夜景权重用同样的方法每张省 400 周期。两档复用上一版 FPGA 配置。 同图周期及分类分数（board_cycles.csv） · 此前的重量化与 ReLU 合并（../image_fused_requant_relu_20261205/README.md）

## 主体细节和框外背景

从 Open Images 官方测试划分取汽车、猫、狗和卡车各 96 张。按照片编号和 Flickr 原图编号排除本工程已有四份 Open Images 照片清单中的图片，并沿用 COCO 训练及验证图的 Flickr 排除名单。入选图片保持主体在中心裁剪内可见。 原图清单（open_images_manifest.csv） · Open Images 作者发布（https://storage.googleapis.com/openimages/web/download_v7.html）

对每张中心裁剪后的 32×32 图片构造三种输入。主体框内和框外分别用同一张图缩至 8×8 后恢复的像素替换，另将整张图缩至 10×10 再恢复。四种图都交给同一个 12×12 整数模型，取景、权重和板端计算量相同。人工标注是矩形框，其中也有背景像素。1,536 个实板预测与整数参考逐项一致。 逐图与逐类（detail_by_image.csv） · 分类汇总（detail_by_class.csv） · 实板分数（board_detail.zip）

| 类别 | 原照片 | 只降主体框内细节 | 只降框外细节 | 整图先降到 10×10 |
| --- | ---: | ---: | ---: | ---: |
| 汽车 | 61 / 96 | 40 / 96 | 57 / 96 | 39 / 96 |
| 猫 | 37 / 96 | 58 / 96 | 38 / 96 | 57 / 96 |
| 狗 | 41 / 96 | 11 / 96 | 39 / 96 | 5 / 96 |
| 卡车 | 44 / 96 | 27 / 96 | 39 / 96 | 22 / 96 |

狗对主体细节最敏感，整图压到 10×10 后常被判成猫。猫的主体变模糊后反而多认对 21 张，说明同一种处理会改变两类的取舍。车辆的主体细节也重要。只降低框外细节使卡车少认对 5 张，误判最多的是汽车。对相机视角还应看主体占比。此前 13 台鱼眼相机即使使用同一个标注车框，保留主体细节使汽车净增 31 张，卡车却少 1 张。 鱼眼的实板同框对照（../image_subject_detail_20261205/README.md）

## 两个起点的等计算量补训

从混源 12×12 和车载适应 12×12 两个权重出发。取 COCO 的四类训练主体各 320 张，使用 CIFAR-10.2 训练和车载训练图保留其他分类能力。每个起点各训练普通照片及框外弱化两个版本，固定 4 轮、每轮 72 次更新、相同批次和翻转顺序。框外弱化只发生在训练时，保留前景掩膜内的像素，外部混合 80% 的低清晰度图像。各组以开发集合的平均准确率变化和最差来源变化选择权重。训练后仍是原 12×12 整数网络。 训练代码（compare_detail.py） · 开发结果（development.csv） · 两起点的整数结果（accuracy.csv）

两个起点和两套普通补训权重各上板 14,652 张，第二层均为 27,725 周期，整网每张约 48,283 周期。

| 图源 | 张数 | 混源起点 → 普通补训 | 车载起点 → 普通补训 |
| --- | ---: | ---: | ---: |
| 新 Open Images | 384 | 191 → 204 | 183 → 208 |
| NICO++ 户外 | 1,268 | 153 → 196 | 185 → 223 |
| AFHQ | 1,000 | 525 → 538 | 530 → 590 |
| CIFAR-10.2 | 2,000 | 948 → 909 | 985 → 925 |
| CIFAR-10 官方 | 10,000 | 6,072 → 5,731 | 5,975 → 5,676 |

混源起点在新 Open Images 多认对 13 张，增加 3.39 个百分点。猫多 7 张、狗多 4 张、卡车多 3 张、汽车少 1 张。车载起点多认对 25 张，增加 6.51 个百分点，卡车少 7 张。两个起点的框外弱化版本在电脑整数评估中均比配对的普通补训少认对 2 张新照片。两个普通补训权重在 CIFAR-10 官方与 CIFAR-10.2 均退步，赛用档采用原权重。 逐来源实板（board_accuracy.csv） · 逐类别实板（board_accuracy_by_class.csv） · 实板逐图（board_accuracy_pairs.zip） · 含框外弱化的整数评估（accuracy.csv）

## 固定权重的卷积周期

第二层共有四组输入通道，每组四个通道。生成的 RISC-V 程序改为每次迭代处理两组。RTL 统计中，10×10 的条件分支从 132 到 84 条，`ADDI` 从 1,135 到 1,087 条。12×12 的两项分别从 228 到 148、从 2,017 到 1,937 条。10×10 每遍都读取 3,456 个权重字、1,920 个激活字，执行 5,184 次向量乘加。12×12 相应为 6,336 个权重字、3,456 个激活字和 9,216 次向量乘加。读取与乘加计数在对应的两种程序间相同。 AutoTile 生成器（../../../../02_验证与工具/tools/autotile/codegen.py） · RTL 指令计数（rtl_instruction_counts.txt） · RTL 周期对照（rtl_cycles10.csv）

| 同权重实板输入 | 正确数 | 第二层每遍 | 整网每张平均周期 | 平均节省 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 官方，10,000 张，10×10 均衡 | 6,140 | 15,645 → 15,405 | 51,609.63 → 51,239.14 | 370.49 |
| 新 Open Images，384 张，12×12 夜景权重单遍 | 153 | 28,125 → 27,725 | 48,682.46 → 48,282.46 | 400 |

10×10 保持 5,437 次镜像复算，单遍和双遍分别省 240 和 480 周期，第 95 百分位由 67,254 降到 66,774 周期。两个尺寸的全部首遍和最终分类分数逐项一致。固件体积变化分别为 21,180 → 21,548 字节、22,476 → 23,212 字节，对应剩余栈为 20,996 与 18,308 字节。FPGA 配置和硬件交接文件逐字节相同。 实板逐图（board_cycles_pairs.zip） · 同一 FPGA 配置的时序与资源（../image_fused_requant_relu_20261205/README.md）

## 运行和复现

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath $photo
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_paired_chunks_30mhz -InputPath $photo

& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ReuseClassifierInput `
  -FuseConv2RequantRelu -PairConv2Chunks -OutputDirectory $output
```

重新构建 12×12 夜景版时加 `-ImageHighBundle 03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck`。用现有 FPGA 配置运行时，将对应目录的 `.bit` 和 `.hwh` 复制到重建的 `shared` 目录。完整构建去掉 `-PrepareOnly`。此前固件可用 `-OverlayDirectory 03_实验与结果/results/pynq_z2/image10_fused_30mhz` 或 `03_实验与结果/results/pynq_z2/image_night_vehicle_fused_30mhz` 复跑。

复测照片补训权重时，用 `-ImageHighBundle 03_实验与结果/results/bench/image_cross_source_detail_20261205/weights/mixed12_ordinary` 构建。相同组合使用单遍模式，另传 `-ImageModelDirectory` 指向该权重目录，便可在批量入口逐项核对整数分数。

新 Open Images 照片由 `02_验证与工具/tools/prepare_cifar_robust_sources.py open-images` 从官方测试框取每类 96 张。原图及标注放在本机 `E:/codexproject/epv32_cross_source_conv2_20261205`。对照使用 `compare_detail.py detail` 生成三种变换。用 `compare_detail.py fit` 传入 COCO 主体训练集、CIFAR-10.2 与车辆训练、开发数组，以及两个权重起点。用 `assess` 重算每组候选。 COCO 准备方法（../image_robustness_20261205/README.md） · 车载数组（../image_object_background_20261205/README.md） · CIFAR-10.2 划分（../image_cifar102_adaptation_20261205/README.md）

RTL 复跑使用 `replay_rtl.py prepare` 将同一批照片和 `resident.bin` 准备成仿真输入。Verilator 编译 PYNQ 顶层及 `simulate_images.cpp` 时使用 `HOST_FEATURES=6`、`HOST_ADDR_WIDTH=16`，并开启已有的 `EPV_ENABLE_VREQ4_RELU`。在各自的固件目录运行仿真器，以 `replay_rtl.py compare` 检查十类分数、镜像决定和各层周期。

## 独立目录复验

在独立解压目录重建两档程序。16 个固件及配套文件与随包文件逐字节相同。8×8 的单遍和均衡、10×10 的单遍和均衡均从正常入口运行。10×10 均衡依次处理同一张图、短 WAV 和同一张图，两次图像分数及 32,732 周期相同，短 WAV 识别为 `yes`。AutoTile 的 29 项检查及 20 条扩展指令编码核对均通过。 固件重建（independent_rebuild.csv） · 四档与交替提交（unpacked_inputs.csv）

同一解压目录复跑原 38 分 49 秒混噪录音。总命中 68 / 192，混噪命中 28 / 96，无目标段误触发 6 次，含目标词段额外触发 0 次。板上 ARM 提取特征，自研 RISC-V 核完成分类和触发判断。9,313 窗的 111,756 个分数、周期和触发决定与上一版实板结果逐项一致，分数与触发决定也与电脑整数复算一致。 复测汇总（unpacked_original_mix.csv） · 逐窗实板结果（unpacked_original_mix.zip）
