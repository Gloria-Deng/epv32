# 四区最大值与均值联合训练

选用第一个训练起点的最大值加均值模型。固定 46,000 张训练图、4,000 张验证图和 2,048 张整数校准图。对每个训练起点，保留已有的随机水平翻转、36 个训练周期和原卷积结构。选定模型使用整数验证成绩最高的权重。

| 对照 | 第一个起点 | 第二个起点 | 采用情况 |
|---|---:|---:|---|
| 原四区最大值 | 2,309 / 4,000 | 2,280 / 4,000 | 对照 |
| 32×32 原图平移后缩小 | 2,315（+6） | 2,270（−10） | 保留原训练方式 |
| 同时保留每区的最大值和均值 | 2,356（+47） | 2,325（+45） | 选用第一个起点 |

平移量在每个方向独立抽取，范围为 −2 至 +2 像素，移出原图的位置以边缘像素填充。移动和翻转只用于训练。各模型的验证和校准预处理一致。各类改对与改错数量（paired_validation.csv） · 平移训练结果（translation_summary.csv） · 均值训练结果（mean_summary.csv）

两层卷积输出 4×4×16 特征。将特征图分成四个 2×2 区域，每个通道保存最大值和四个值的和除以 4，整数均值在除法前加 2 实现就近取整。分类器先读 64 个最大值，再读 64 个均值。十分类器新增 640 字节 INT8 权重。整数计算（../../../../02_验证与工具/tools/cifar_quadrants.py） · 固件（../../../../01_设计源码/sw/bench/board_demo.c）

## 重训与构建

从源库根目录运行。训练过程中的中间文件可写到独立目录。

```powershell
$train = 'G:/我的云端硬盘/CIE高校/01_复现数据/CIFAR-10/cifar10-train.parquet'
$out = 'E:/codexproject/epv32_remaining'
$initial = @('03_实验与结果/results/bench/cifar_live_20261202/cifar_retrained.pt', `
             '03_实验与结果/results/bench/cifar_mean_20261204/init2_backbone.pt')
python 02_验证与工具/tools/train_cifar_quadrants.py $train --initial @initial --modes joint --out "$out/cifar_original"
python 02_验证与工具/tools/train_cifar_quadrants.py $train --initial @initial --modes joint --translate --out "$out/cifar_translation"
python 02_验证与工具/tools/train_cifar_quadrants.py $train --initial @initial --modes joint --include-mean --out "$out/cifar_mean"
& ./02_验证与工具/tools/reproduce_cifar_board.ps1 -Stage Build -Variant mean_continuous -Jobs 1 -OutputDirectory $out
```

所选权重、分类器和浮点模型分别见 卷积权重（cifar_int8.h）、分类权重（cifar_quadrants.npz） 和 浮点模型（model.pt）。

## 低分差图片的翻转补判

主机先运行原图。当第一与第二名的整数分差最多为 2 时，水平翻转量化后的 8×8 图片再运行一次，把两次同类分数以 16 位整数相加后选最高分。同分时取类别编号较小者。2,048 张固定训练校准图仅用于统计分差，阈值 2 覆盖 406 张（19.82%），下一个阈值 3 覆盖 544 张（26.56%），超过 25% 的预算。

| CIFAR-10 样本 | 原图正确数 | 补判后正确数 | 二次推理 | 改对 / 改错 |
|---|---:|---:|---:|---:|
| 4,000 张固定验证图 | 2,356 | 2,408 | 785（19.625%） | 132 / 80 |
| 10,000 张官方测试图 | 5,699 | 5,848 | 1,981（19.81%） | 359 / 210 |

从项目源库根目录执行下列命令。`$train` 和 `$test` 分别指向官方训练集和测试集的 Parquet 文件。CSV 包含原图、镜像及最终分数。加 `--board` 时，翻转条件和最终类别直接使用板上分数。再加 `--verify` 可逐张与电脑独立计算的十类分数核对。总用时包含读图、预处理、推理和写出结果，打开 `--verify` 时还包含独立计算。板卡请求用时单独列出，加载 FPGA 配置发生在计时前。

连接使用现有 `EPV32_DEMO_HOST`、`EPV32_DEMO_USER` 和 `EPV32_DEMO_PASSWORD` 环境变量。可加 `--limit 100` 先运行前 100 张，或加 `--overlay-dir` 指定自行构建的同模型配置。 运行程序（../../../../02_验证与工具/tools/eval_cifar_flip.py）

```powershell
python -B 02_验证与工具/tools/eval_cifar_flip.py $train --calibrate
python -B 02_验证与工具/tools/eval_cifar_flip.py demo/pynq_z2/deer_test26.png
python -B 02_验证与工具/tools/eval_cifar_flip.py demo/pynq_z2/deer_test26.png --board
python -B 02_验证与工具/tools/eval_cifar_flip.py $test --output cifar_flip_test.csv
python -B 02_验证与工具/tools/eval_cifar_flip.py $test --output cifar_flip_board.csv --board --verify
```
