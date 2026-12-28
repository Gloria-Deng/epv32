# 10×10 四区模型的平移训练与跨分辨率蒸馏

保留正式权重。验证选出的候选在 CIFAR-10 官方测试集的均衡模式多认对 26 张、少复算 292 张，在 CIFAR-10.1 多认对 10 张，在 CIFAR-10.2 少认对 35 张。两次训练起点对教师训练的响应方向相反。以下候选结果使用固件的整数计算方式在电脑上得到。

## 训练与选择

沿用正式模型的两层卷积、四个区域的最大值与整数均值，以及读取 128 个特征的十分类器。两个起点是上次 10×10 尺寸比较保存的权重。每次使用 CIFAR-10 官方训练部分的固定划分，46,000 张训练、4,000 张验证，从训练组取同样 2,048 张校准。

每张训练图采用原图或上下左右平移 3 个像素。原图占一半，四种平移各占八分之一，空出的位置复制边缘像素。学生用相同图像的 10×10 面积缩放结果，输入与固件一样先取整。两组每次都读一对原朝向与水平镜像。普通组用类别标签，教师组再加入现有 32×32 教师在对应平移图上的两朝向平均概率，并惩罚学生两种朝向的分类差异。旧 8×8 蒸馏只使用原图和水平镜像的教师输出。旧教师在同一验证集上单朝向认对 3,276 / 4,000，两朝向分数平均后认对 3,364 / 4,000。旧蒸馏训练结果（../cifar_joint_20261203/distillation_summary.csv） · 跨分辨率的同图训练方法（https://openaccess.thecvf.com/content/CVPR2022/papers/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.pdf）

正式阈值 10 在 2,048 张校准图上复算 1,135 张。每个候选取满足这一校准次数上限的最大整数阈值。各组训练 10 次，以整数均衡模式的验证正确数选取权重，分数相同时取单次正确数较高者。入选权重在校准图复算 1,078 张，确定阈值为 8。三个测试集在候选和阈值确定后用于逐图比较。选定结果（selection.csv） · 各阶段整数验证（training.csv） · 候选逐图验证（validation.csv）

| 权重 | 单次正确 / 4,000 | 均衡正确 / 4,000 | 均衡复算 |
|---|---:|---:|---:|
| 正式版 | 2,440 | 2,494 | 2,152 |
| 起点 1、普通训练 | 2,471 | 2,485 | 2,073 |
| 起点 1、教师训练 | 2,441 | 2,462 | 2,003 |
| 起点 2、普通训练 | 2,416 | 2,501 | 2,110 |
| 起点 2、教师训练 | 2,439 | **2,512** | 2,004 |

## 逐图比较

| 测试集 | 模式 | 正式正确 | 候选正确 | 改对 | 新错 | 正式 → 候选复算 |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方，10,000 张 | 单次 | 5,943 | 6,004 | 1,068 | 1,007 | 0 → 0 |
| CIFAR-10 官方，10,000 张 | 均衡 | 6,140 | 6,166 | 886 | 860 | 5,437 → 5,145 |
| CIFAR-10.1 v6，2,000 张 | 单次 | 932 | 968 | 232 | 196 | 0 → 0 |
| CIFAR-10.1 v6，2,000 张 | 均衡 | 966 | 976 | 171 | 161 | 1,259 → 1,171 |
| CIFAR-10.2，2,000 张 | 单次 | 956 | 946 | 221 | 231 | 0 → 0 |
| CIFAR-10.2，2,000 张 | 均衡 | 984 | 949 | 163 | 198 | 1,254 → 1,136 |

官方集均衡模式中，汽车多认对 66 张、猫少认对 61 张。CIFAR-10.2 的下降在单次模式已经出现，复算后差距进一步扩大。电脑复现的正式权重在官方集和 CIFAR-10.2 共 12,000 张图的标签、单次类别、均衡类别及复算决定与此前实板记录逐图一致。各类别汇总（test_summary.csv） · 官方集（cifar10-test_images.csv） · CIFAR-10.1（cifar10.1_v6_images.csv） · CIFAR-10.2（cifar10.2_images.csv） · 此前实板记录（../temporal_size_20261204/README.md）

## 固定复算遍数

保留正式权重的首遍分数和阈值 10，仅将触发后的第二次计算换成冻结的候选权重。使用训练校准图按导出方式还原两套分数的量化单位，分别为 0.10698773 和 0.19457178，重新导出的整数卷积与分类参数均与各自权重文件一致。把候选分数乘以 119,186、加 32,768，再除以 65,536 向下取整，便能换到正式分数单位后相加。固定验证集的三种方法均复算 2,152 张。正式镜像认对 2,494 张，候选复算原朝向认对 2,531 张，候选复算镜像认对 2,543 张，因此选择候选镜像。分数单位（fusion_scale.csv） · 验证选择（fusion_selection.csv） · 逐图验证（fusion_validation.csv）

冻结方向和换算值后，回顾此前已经评估过的三个公开测试集。每一张图的计算次数都与正式权重相同。

| 测试集 | 正式正确 | 候选镜像正确 | 改对 | 新错 | 两者各自复算 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方，10,000 张 | 6,140 | 6,235 | 605 | 510 | 5,437 |
| CIFAR-10.1 v6，2,000 张 | 966 | 980 | 127 | 113 | 1,259 |
| CIFAR-10.2，2,000 张 | 984 | 963 | 107 | 128 | 1,254 |

候选镜像在官方集多认对 95 张，CIFAR-10.2 仍少认对 21 张，保留为离线试验。14,000 张图的首遍类别和复算决定逐图与正式结果一致，未触发复算的最终类别全部相同。各类别汇总（fusion_test_summary.csv） · 官方集（fusion_cifar10-test_images.csv） · CIFAR-10.1（fusion_cifar10.1_v6_images.csv） · CIFAR-10.2（fusion_cifar10.2_images.csv）

现用 10×10 两层卷积权重占 576 和 2,304 字节，卷积偏置及乘数共 256 字节，四区分类器参数占 1,360 字节。双权重常驻固件已实装，第二组参数增加 4,496 字节，完整程序合计 26,176 字节，可用栈为 16,372 字节。三批共 14,000 张的板上结果与上表逐图一致，其中官方集板内平均用时为 1.7774 ms。成品、三套实板结果与运行方法（../application_20261204/README.md#同一遍数的两种图像配置）

## 复现

从项目源代码根目录运行。将 `$train` 和 `$official` 分别设为 CIFAR-10 官方训练和测试 Parquet，将 `$work` 设为输出目录。将 `$teacher` 指向旧训练生成的 `teacher.pt`，也可用第一条命令重训后指向 `$work/teacher/teacher.pt`。`$cifar101` 使用与标签文件相邻的 `cifar10.1_v6_data.npy`，`$cifar102` 可直接指向原始 `cifar102_test.npz`。这里报告的是相同图像和标签，使用两种文件格式的整数输入一致。CIFAR-10.1 v6（https://github.com/modestyachts/CIFAR-10.1） · CIFAR-10.2（https://github.com/modestyachts/cifar-10.2） · 原始文件实板核对（../application_20261204/README.md#同一次连接处理不同输入）

```powershell
python -B 02_验证与工具/tools/train_cifar_teacher.py $train --out "$work/teacher"
python -B 02_验证与工具/tools/train_cifar_multiview.py train $train --teacher $teacher --out "$work/fit" --epochs 10 --threads 10
$choice = Import-Csv "$work/fit/selection.csv" | Select-Object -First 1
python -B 02_验证与工具/tools/train_cifar_multiview.py evaluate --test $official $cifar101 $cifar102 --candidate "$work/fit/$($choice.model)" --margin $choice.threshold --out "$work/compare"
```

固定复算遍数的试验可直接读取此目录冻结的候选权重。

```powershell
$trial = '03_实验与结果/results/bench/image_learning_20261204'
python -B "$trial/compare_second_pass.py" --train $train --out "$work/fusion"
python -B "$trial/compare_second_pass.py" --test $official $cifar101 $cifar102 --out "$work/fusion"
```

单套候选权重可用现有共享 FPGA 固件的构建入口，指定本目录的 `candidate` 为 `-ImageHighBundle`，并指定 `-Image10BalancedMargin 8`。候选权重（candidate/） · 构建脚本（../../../../02_验证与工具/tools/build_shared_inference.ps1）
