# 四区最大值与均值联合训练

选用第一个训练起点的最大值加均值模型。固定 46,000 张训练图、4,000 张验证图和 2,048 张整数校准图。对每个训练起点，保留已有的随机水平翻转、36 个训练周期和原卷积结构。选定模型使用整数验证成绩最高的权重。

| 对照 | 第一个起点 | 第二个起点 | 采用情况 |
|---|---:|---:|---|
| 原四区最大值 | 2,309 / 4,000 | 2,280 / 4,000 | 对照 |
| 32×32 原图平移后缩小 | 2,315（+6） | 2,270（−10） | 保留原训练方式 |
| 同时保留每区的最大值和均值 | 2,356（+47） | 2,325（+45） | 选用第一个起点 |

平移量在每个方向独立抽取，范围为 −2 至 +2 像素，移出原图的位置以边缘像素填充。移动和翻转只用于训练。各模型的验证和校准预处理一致。[各类改对与改错数量](paired_validation.csv) · [平移训练结果](translation_summary.csv) · [均值训练结果](mean_summary.csv)

两层卷积输出 4×4×16 特征。将特征图分成四个 2×2 区域，每个通道保存最大值和四个值的和除以 4，整数均值在除法前加 2 实现就近取整。分类器先读 64 个最大值，再读 64 个均值。十分类器新增 640 字节 INT8 权重。[整数计算](../../../tools/cifar_quadrants.py) · [固件](../../../sw/bench/board_demo.c)

## 重训与构建

从源库根目录运行。训练过程中的中间文件可写到独立目录。

```powershell
$train = 'G:/我的云端硬盘/CIE高校/01_复现数据/CIFAR-10/cifar10-train.parquet'
$out = 'E:/codexproject/epv32_remaining'
$initial = @('results/bench/cifar_live_20261202/cifar_retrained.pt', `
             'results/bench/cifar_mean_20261204/init2_backbone.pt')
python tools/train_cifar_quadrants.py $train --initial @initial --modes joint --out "$out/cifar_original"
python tools/train_cifar_quadrants.py $train --initial @initial --modes joint --translate --out "$out/cifar_translation"
python tools/train_cifar_quadrants.py $train --initial @initial --modes joint --include-mean --out "$out/cifar_mean"
& ./tools/reproduce_cifar_board.ps1 -Stage Build -Variant mean_continuous -Jobs 1 -OutputDirectory $out
```

所选权重、分类器和浮点模型分别见 [卷积权重](cifar_int8.h)、[分类权重](cifar_quadrants.npz) 和 [浮点模型](model.pt)。
