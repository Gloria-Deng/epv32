# 新背景下的猫狗与车辆识别

在 PYNQ-Z2 的 12×12 单遍档上比较同一批有标签图片。自研 RISC-V 核采用同一份 FPGA 配置、同一条整数推理路径和实测 30.303 MHz 主频。训练时通过不同背景图片改变第一层输出的通道统计，导出仍是原两层卷积和四区分类器。MixStyle 论文（https://openreview.net/forum?id=6xHJ37MVxxp） · 实现（train_contexts.py）

## 实板准确率

| 图源 | 图片数 | 赛用 10×10 | 原 12×12 | 普通训练 | 混合卷积特征 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 10,000 | 6,140 | 6,072 | 6,011 | 5,971 |
| CIFAR-10.1 | 2,000 | 966 | 968 | 958 | 947 |
| CIFAR-10.2 | 2,000 | 984 | 948 | 928 | 922 |
| STL-10 九类 | 7,200 | 3,609 | 3,924 | 3,762 | 3,776 |
| COCO 六类裁图 | 269 | 89 | 98 | 107 | 105 |
| Open Images 测试部分 | 512 | 215 | 235 | 236 | 240 |
| Open Images 验证部分 | 384 | 185 | 200 | 198 | 205 |
| CINIC-10 的 ImageNet 子集 | 1,280 | 596 | 591 | 566 | 578 |
| 新增 NICO++ 户外照片 | 1,268 | 175 | 153 | 199 | **206** |

加入昏暗和草地照片后的普通训练在新户外图多认对 46 张，混合卷积特征又多认对 7 张。相对正式 10×10，最终配置在户外多认对 31 张，增加 2.44 个百分点，其中汽车 26→36、猫 53→67、狗 11→20、卡车 85→83。相比普通训练，混合后的汽车和卡车相同、猫多 8 张、狗少 1 张。该权重作为户外可选档。赛用默认采用原 10×10 权重。以既有图源为重的插值版，在新户外图为 160 / 1,268，CIFAR-10 为 6,135 / 10,000。户外优先版逐图源汇总（board_context/board_by_source.csv） · 各类别与常见误判（board_context/board_by_class.csv） · 插值版逐图源汇总（board_interpolation/board_by_source.csv）

## 第二层卷积，12×12 单遍

第二层产生 8×8 个位置。前六行仍计算 2 列 × 3 行的块。末两行改为 3 列 × 2 行、3 列 × 2 行、2 列 × 2 行，共 11 块。原写法把末两行分成四个 2×2 块，总计 12 块。每遍使用同样 9,216 次整数点积，RTL 仿真实际读取的权重从 6,912 降到 6,336 个 32 位字，激活读取从 3,584 降到 3,456 个 32 位字。局部地址及栈读取另外增加 40 个字。片上固件增加 512 字节，可用栈为 18,972 字节。RTL 运行读数（conv2_tail_reads.txt） · 产生代码（../../../../02_验证与工具/tools/autotile/codegen.py） · PULP-NN 寄存器内复用（https://github.com/pulp-platform/pulp-nn）

固定原 12×12 权重，对同一批 24,913 张图在 PYNQ-Z2 逐图比较。全部类别分数与预测逐项一致。第二层每遍从 **30,949 降至 29,579 周期**，每张整网平均从 **51,545.77 降至 50,175.77 周期**，正好省 **1,370 周期**，相当于 0.0452 ms。第 95 百分位从 51,550 降至 50,180 周期，卷积第一层、池化和分类周期分别为 16,305 和 3,859。使用同一 FPGA 配置，8×8 程序、普通短语音程序及连续语音程序逐字节一致。独立生成的常规 10×10 的 C 代码和可执行文件逐字节一致。实板分层与整网周期（conv2_tail_cycles.csv）

户外权重合并新版内核后，同一批 24,913 张图的分数和预测亦逐项一致，仍在户外图认对 206 张。每张整网平均 50,175.73 周期，约 1.6558 ms。户外权重固定周期对照（combined/conv2_tail_cycles.csv） · 实板逐图结果（board_per_image.zip）

常规 12×12 单遍档使用 `-HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_resolution12_30mhz`。户外版使用相同参数，将目录换成 `03_实验与结果/results/pynq_z2/image_context_30mhz`。

## 解压复验

在独立目录重建户外版，五份固件和工程包内逐字节一致。解压后，从普通入口顺序提交同一张照片、一条 WAV、同一张照片，两次图片分数与周期相同，短 WAV 识别为 `yes`。另对每类取 16 张户外照片复跑，64 张的全部分类分数及各层周期与整批实板结果相同。AutoTile 现有 29 项检查全部通过。固件比较（unpacked_firmware_compare.txt） · 解压目录实板读数（unpacked_sample.csv）

## 新图与训练对照

从作者发布的 NICO++ Track 1 提取昏暗、草地、户外三个背景中的猫、狗、汽车和卡车。研究划分以这些标签为基础。昏暗和草地使用 1,899 张训练图及 470 张开发图。所有 1,268 张户外图只做实板评估。用原样和水平镜像的缩略图检查同批相似照片以及已用的 CIFAR、STL、COCO、Open Images、CINIC-10 图，训练与开发移除 448 张，户外移除 85 张。逐张比较普通照片入口与批量入口，12×12 输入的 547,776 个字节全部一致。NICO++ 作者发布（https://github.com/xxgege/NICO-plus） · 训练及开发原图编号（train_partitions.csv） · 户外原图编号（test_partitions.csv）

两个 12×12 起点分别按同一批次顺序训练两个版本，每次运行 4 轮，在第 2、4 轮导出。每批新照片均衡抽取两种背景中的四类，两个版本共用翻转、训练预算、分类损失及原 CIFAR 权重提供的训练目标。混合版在约一半批次，保持第一层输出的空间形状，将猫与另一背景的猫、狗与另一背景的狗等配对，混合每通道的均值和标准差。四区分类输入尺寸、权重形状及推理代码均相同。

开发集固定两组配对。重视既有图源的一组，以四来源中最低准确率变化较高者优先，选中混源起点、第 4 轮、权重插值 0.25，两种训练各用相同插值。四类背景优先的一组以新开发图四类中最低准确率增幅排序，选中同一起点的第 2 轮，使用完整训练权重。两组参数均在查看户外评估结果前选定。插值全部对照（development_interpolation.csv） · 插值选择（selected_interpolation.csv） · 新背景选择（selected_context.csv）

## 户外照片为什么难认

起点模型将 447 张狗图中的 209 张、400 张汽车图中的 158 张判成飞机。抽看错图时，许多照片的主体只占场景一小部分，天空、水面、公路和山地占了大量画面。采用同一 12×12 起点模型，中心方形裁图和把整张原图直接压成方形都认对 153 张，保留比例后用边缘填满方形认对 112 张。对宽高比超过 1.5 的卡车照片，保留完整画面并压成方形使正确数从 30 到 38 张，所有类型加总的收益被其他类别抵消。裁剪逐类对照（resolution/crop_by_class.csv） · 逐图尺寸与分类（resolution/crop_by_photo.csv）

另一项只在电脑上运行，沿用此前在原生 32×32 和 10×10 回放两种输入上配对训练的 32×32 模型。原生 32×32 认对 145 / 1,268 张，将同一批图缩到 10×10 再恢复到 32×32 时认对 159 张。输入分辨率的收益随图源变化。后续可用人工主体框在同一原图中量出主体占比和裁剪后的可见比例，分别验证这两个因素对准确率的影响。同图分辨率逐类对照（resolution/resolution_by_class.csv）

## 复跑

从源码根目录运行。NICO++ 原始发布可用 `--track-zip` 指向作者的 `track_1.zip`，直接下载命令按同一发布文件选取三种背景。先执行训练及开发划分，再把两份数据加入相似图片检查，生成户外评估文件。

```powershell
$study = '03_实验与结果/results/bench/image_context_20261205'
$work = 'E:/codexproject/epv32_context_images_20261205'
$starts = '03_实验与结果/results/bench/image_resolution_20261205'
$cifar = 'E:/codexproject/epv32_firmware_inference/cifar10-train.parquet'
$stl = 'E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$coco = 'E:/codexproject/epv32_source_robustness_20261205'
python -B "$study/collect_nico_contexts.py" --out "$work/original"
$against = @($cifar, $stl, "$coco/coco_train.npz", "$coco/coco_dev.npz", "$shift/cifar102_source_train.npz", "$shift/all_sources.npz")
python -B "$study/prepare_contexts.py" --originals "$work/original" --against @against --out "$work/sets" --split train
$against += @("$work/sets/train.npz", "$work/sets/development.npz")
python -B "$study/prepare_contexts.py" --originals "$work/original" --against @against --out "$work/sets" --split test

$sets = @('--cifar', $cifar, '--stl', $stl, '--cifar102-dev', "$shift/cifar102_split_dev.npz",
          '--context-train', "$work/sets/train.npz", '--context-dev', "$work/sets/development.npz")
foreach ($start in @('formal12','mixed12')) {
    $seed = @{ formal12 = 20261301; mixed12 = 20261302 }[$start]
    foreach ($mode in @('ordinary','style')) {
        python -B "$study/train_contexts.py" --initial "$starts/$start" @sets --out "$work/${start}_$mode" --mode $mode --seed $seed
    }
}
python -B "$study/select_contexts.py" --trials $work --starts $starts @sets --out "$work/selected"
python -B "$study/select_contexts.py" --focus-only --trials $work --starts $starts @sets --out "$work/focused"
python -B "$study/compare_board.py" prepare --previous "$shift/all_sources.npz" --previous-summary '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/board_by_source.csv' --held "$work/sets/test.npz" --out "$work/board"
```

原 10×10 档用 `-HighResolution -Balanced`，三个 12×12 权重分别用 `-HighResolution -SinglePass`。以下为背景优先的实板流程。将 `$recipe` 换成 `selected` 可复测插值权重。

```powershell
$recipe = 'focused'
$board = "$work/board/$recipe"
New-Item -ItemType Directory -Path $board -Force | Out-Null
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath "$work/board/board_inputs.npz" -ImageResults "$board/default.csv"
foreach ($mode in @('initial','ordinary','style')) {
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle "$work/$recipe/$mode" -OutputDirectory "$board/$mode"
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$board/$mode/shared"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -ImageModelDirectory "$work/$recipe/$mode" -OverlayDirectory "$board/$mode/shared" -ImageTestPath "$work/board/board_inputs.npz" -ImageResults "$board/$mode.csv"
}
python -B "$study/compare_board.py" summarize --captures $board --ranges "$work/board/board_ranges.csv" --out "$work/board/summary_$recipe"
```
