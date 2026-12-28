# 跨图源准确率与第二层卷积实板验收

2026 年 12 月 5 日，在 PYNQ-Z2 上完成验证的 RV32IM 端侧神经网络加速芯片原型。测试频率为实测 30.303 MHz。新版第二层卷积已用于默认配置，原权重的各类分数和全部复算决定逐图一致。混源训练权重供显式选择。

## 实板结果

三个版本各完成同一批 21,469 张图。原权重和新版内核的首遍、镜像、最终分数以及复算次数逐图一致。混源版保留原首遍权重和逐图复算决定，只在原本需要水平镜像时使用新权重。三版都和独立的 Python 整数计算逐图核对。逐图记录（board_per_image.zip） · 按来源汇总（board_by_source.csv） · 按类别和误判类别汇总（board_by_class.csv）

| 图源 | 原权重 | 混源权重参与镜像 | 净增正确张数 | 准确率变化 | 固定原权重每张省周期 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方测试 | 6,140 / 10,000 | 6,166 / 10,000 | +26 | +0.26 个百分点 | 1,253.48 |
| CIFAR-10.1 v6 | 966 / 2,000 | 976 / 2,000 | +10 | +0.50 个百分点 | 1,323.15 |
| CIFAR-10.2 | 984 / 2,000 | 968 / 2,000 | −16 | −0.80 个百分点 | 1,321.12 |
| STL-10 九类 | 3,609 / 7,200 | 3,726 / 7,200 | +117 | +1.625 个百分点 | 1,290.40 |
| 新取 COCO 的六类主体裁图 | 89 / 269 | 96 / 269 | +7 | +2.602 个百分点 | 1,403.64 |
| 本批合计 | 11,788 / 21,469 | 11,932 / 21,469 | +144 | +0.671 个百分点 | 1,280.54 |

混源版改对 1,080 张，改错 936 张。STL-10 每类 800 张，狗 206→226、猫 239→247、汽车 575→597、卡车 373→384、鸟 268→297。此前的双权重配置在 STL-10 为 3,670 张，混源版多 56 张。CIFAR-10.2 的卡车由 114 / 200 降到 99 / 200，是该来源主要退步。COCO 的狗同为 10 / 48，猫 16→14，卡车 12→16。COCO 的 269 张为有主体标注的六类方形裁图，其中飞机 29 张，其余类别各 48 张。COCO 图像编号和裁剪坐标（coco_partition.csv） · 上一版双权重结果（../image_transfer_20261204/README.md）

## 同一张图为什么容易认错

下采样对照采用同一个 32×32 分类模型。模型先在 CIFAR-10 原训练集上同时见过完整 32×32 和 10×10 后放回 32×32 的两种输入，再对每张测试图做两种推理。官方测试整体由 7,903 张正确降为 6,714 张，STL-10 从 4,446 降为 3,775 张。STL-10 每类 800 张，卡车 494→294、鸟 452→315、猫 288→268、狗 273→259、汽车 581→552。官方 CIFAR-10 的猫 587→482、狗 692→548。这个对照量出丢失空间细节的影响，使用的 32×32 模型只在电脑上运行。同一权重逐类对照（matched_resolution/resolution_by_class.csv） · 只用原 32×32 训练过的模型对照（resolution_by_class.csv）

另取 104 张 COCO 主体裁图。用人工轮廓及外侧一像素固定主体，在 32×32 图上替换背景，再送进正式 INT8 模型。比较同类供体背景和易混类别供体背景，78 / 104 张改变分类，其中汽车 14 / 18、卡车 12 / 18、猫 13 / 18、狗 15 / 18。两种背景分别认对 36 张和 25 张，原图认对 31 张。卡车在两组背景中是 5→9，背景影响的方向随类别和供体而变。这 104 张只用于定位问题，与 269 张实板评估图完全分开。逐图对照（background_by_image.csv） · 逐类对照（background_by_class.csv） · COCO 官方数据（https://cocodataset.org/#download）

两个训练起点各做一次配对。两种训练保持相同迭代、边缘颜色扰动、猫狗和汽车卡车间的区分训练。混源训练用 3,600 张 STL-10 官方训练图补充相同类别，另从其官方训练部分留 900 张选权重。CIFAR-10 使用原划分的 46,000 张训练图和 4,000 张验证图。两套混源权重直接替换首遍时，验证图中 STL-10 分别增加 7 和 27 张，CIFAR-10 分别减少 40 和 23 张。保留首遍后，验证选出的混源镜像配置分别在 CIFAR-10 和 STL-10 增加 42 和 16 张。定好权重和复算分数比例后才运行板上测试，COCO 图均未参与训练或选择。训练曲线（training） · 镜像候选逐项比较（replay_validation.csv） · 整数分数比例（replay_model/fusion_scale.csv）

## 第二层卷积

使用 2 列 × 3 行的输出块，六个向量寄存器分别保存六个位置的累加值，另外两个保存权重和重新量化乘数。每四个输入通道的相邻输出共享 5 行 × 4 列输入，原逐行实现读取 3 行 × 8 列。以独立图像固件做 RTL 仿真，实际执行的输入读取由 2,304 减为 1,920 个 32 位字，重用乘数再少读 80 个 32 位字。5,184 次 `VMAC4S` 和 3,456 个 32 位权重字相同。GCC 保留输入通道循环的版本最快，两种跨行尺寸和展开写法均以相同权重测过。生成代码（../../../../02_验证与工具/tools/autotile/codegen.py） · 六种写法实板比较（kernel_pilot.csv） · 仿真计数（conv2_instruction_counts.txt） · 仿真代码（pynq_conv2_loads.v） · PULP-NN 开源实现（https://github.com/pulp-platform/pulp-nn）

| 固定原权重测量 | 旧周期 | 新周期 | 节省 |
|---|---:|---:|---:|
| 第二层卷积，每遍 | 17,165 | 16,385 | 780（4.54%） |
| 首遍整网 | 34,131 | 33,319 | 812 |
| 官方 10,000 张，每张平均，含镜像 | 54,065.66 | 52,812.17 | 1,253.48（2.32%） |
| 五图源，每张平均，含镜像 | 55,260.74 | 53,980.20 | 1,280.54（2.32%） |
| 官方 10,000 张，第 95 百分位，含镜像 | 70,436 | 68,812 | 1,624 |

官方集平均板内耗时 1.7842→1.7428 ms。混源版平均为 52,663.52 周期（约 1.7379 ms），与纯内核版分别测得。带新版内核的常驻固件由 21,316 减到 21,196 字节，剩余栈由 21,228 增到 21,348 字节。混源常驻固件为 26,048 字节，剩余栈 16,500 字节。三个版本加载同一份 FPGA 配置。独立的 8×8、普通短语音、连续语音固件逐字节相同。固件空间（firmware_sizes.csv） · 原版板上输出（board_original.txt） · 新版内核板上输出（board_kernel.txt） · 混源版板上输出（board_mixed.txt）

## 构建和复跑

在源码根目录运行。将 `$images` 换成带标签的单一图源。本批图像按 来源起止序号（test_source_ranges.csv） 合成队列，构造时使用每张原样 32×32 RGB 图及其标签。用批量入口逐图核对过合并前后的板端输入字节。原始图像准备说明（../image_transfer_20261204/README.md）

```powershell
$report = '03_实验与结果/results/bench/image_conv2_20261205'
$reference = 'E:/codexproject/epv32_image_reference'
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile row -OutputDirectory $reference
Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$reference/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory "$reference/shared" -ImageTestPath $images -ImageResults ./original.csv
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $images -ImageResults ./kernel.csv
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image_transfer_30mhz -ImageTestPath $images -ImageResults ./mixed.csv
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageReplayBundle "$report/replay_model" -OutputDirectory 'E:/codexproject/epv32_image_mixed'
```

从独立解压位置运行时，用 `-CredentialPath` 引用本机已有的板卡登录文件。构建 FPGA 时省去 `-PrepareOnly`。需要复现数据对照时，`$rawStl` 指向 STL-10 原文件目录，`$annotations` 指向 COCO 2017 验证标注中的 `instances_val2017.json`。训练数据与选参只使用官方训练部分。

```powershell
$work = 'E:/codexproject/epv32_source_repeat'
New-Item -ItemType Directory -Path $work -Force | Out-Null
python -B 02_验证与工具/tools/eval_cifar_image_transfer.py --prepare-stl $rawStl --stl-split train --stl-output "$work/stl10-train-cifar9.npz"
python -B 02_验证与工具/tools/prepare_cifar_coco.py --annotations $annotations --out "$work/coco"
python -B 02_验证与工具/tools/diagnose_cifar_transfer.py --sources $official $cifar101 $cifar102 $stltest --teacher $teacher --matched-train $train --out "$work/resolution"
python -B 02_验证与工具/tools/diagnose_cifar_transfer.py --background "$work/coco/coco_diagnostic.npz" --out "$work/background"
python -B 02_验证与工具/tools/train_cifar_transfer.py --train $train --stl "$work/stl10-train-cifar9.npz" --initial 03_实验与结果/results/bench/cifar10x10_20261204/model.pt --seed 20261251 --out "$work/start1"
python -B 02_验证与工具/tools/train_cifar_transfer.py --train $train --stl "$work/stl10-train-cifar9.npz" --initial 03_实验与结果/results/bench/image_learning_20261204/candidate/model.pt --seed 20261252 --out "$work/start2"
python -B 02_验证与工具/tools/select_cifar_transfer_replay.py --cifar $train --stl "$work/stl10-train-cifar9.npz" --candidates "$work/start1/cifar-only" "$work/start1/mixed-source" "$work/start2/cifar-only" "$work/start2/mixed-source" --out "$work/replay"
```

`$teacher` 用工程的 32×32 训练程序（../../../../02_验证与工具/tools/train_cifar_teacher.py） 生成。其余四个数据路径同上一版的复跑说明。五个图源的成对实板汇总可使用 汇总程序（summarize_board.py） 重新生成。

## 工程包解压复验

在独立目录重新构建五份固件，结果与包内版本逐字节一致。AutoTile 29 项现有检查全部通过。实板运行 8×8 单遍、8×8 均衡、10×10 单遍、10×10 均衡，每档按图片、普通短 WAV、同一张图片的顺序运行，两次图片分数一致。连续 WAV 的 25 个窗口与电脑复算的 300 个分类分数、25 个触发决定一致。五个图源各复跑 16 张，两种图像配置的分数、镜像决定和周期均与各自完整实板结果逐项一致。默认档复验（unpacked_default_sample.csv） · 混源档复验（unpacked_mixed_sample.csv）
