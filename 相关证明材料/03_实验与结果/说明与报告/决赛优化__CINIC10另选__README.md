# 另选图像与分差对照

**同一组 2,560 张图，8×8 快速档认对 1,126 张，均衡档 1,108 张，12×12 单遍 1,153 张。** 这组用于比较事先选好的参数，单独报告。未据此调整权重。

本次输入（cinic_imagenet_test.npz）　原文件、图片编号与类别（cinic_imagenet_manifest.csv）　汇总（../../../results/finals/conv1/independent/mirror_policy.csv）　12×12 逐图结果（../../../results/finals/conv1/independent/board12_single.csv）　实测与复算步骤（../../../results/finals/conv1/README.md#复现步骤）

## 数据来自哪里

取 CINIC-10（https://huggingface.co/datasets/flwrlabs/cinic10） 的验证部分，保留文件名符合 ImageNet 编号格式的图片。按 生成程序（../../../../02_验证与工具/tools/prepare_cifar_shift.py） 的固定顺序，每类从 768 张备选中取 256 张，共十类。保存的是 32×32 三通道原始图片和类别编号。输出名里的 test 表示项目另选评估用途，数据集分区是 valid。

排除三个早期清单中的图片编号，再与原有 23,645 张及其水平镜像比对。将原图按 4×4 区域求均值缩至 8×8，去均值后按向量长度归一化。与已有图相似度达到 0.995 的候选跳过。另选集内部使用同样的原图和镜像检查。这个处理排除已知同图和高度相似图，不能保证相同物体从未在其他图片中出现。

## 复现

从解压工程根目录、激活后的评估环境执行。`$other` 指向本目录的 cinic_imagenet_test.npz，`$data` 指向原有输入（../../../../04_数据与参考/data/当前复现输入/epv32_cifar102_adaptation/all_sources.npz）。默认读取既有实板表，在解压副本更新统计。重新测量 12×12 时按连接说明（../../../results/finals/README.md）设置当前进程的连接信息。

~~~powershell
python 02_验证与工具/tools/finals_mirror.py $data --other $other
python 02_验证与工具/tools/finals_mirror.py $data --other $other --measure-other12 "$dest/board12_single.csv"
~~~

若从下载的验证分区重做选图，在安装 PyArrow 的环境中令 `$parquet` 为该分区文件，`$dest` 为新目录。本次使用 PyArrow 26.0.0。仅用现有输入做复算无需安装它。

~~~powershell
$exclude = Get-ChildItem -LiteralPath 03_实验与结果/results/bench -File -Recurse -Filter 'cinic*manifest.csv' | Select-Object -ExpandProperty FullName
python 02_验证与工具/tools/prepare_cifar_shift.py cinic --split validation --parquet $parquet --per-class 256 --exclude-manifest @exclude --against $data --unique-within --out "$dest/selection"
~~~

12×12 两次独立实测的分数、类别、遍数和周期逐图一致（../../../results/finals/conv1/independent/board12_single.csv）。与快速档相比，278 张改对、251 张改错。另与均衡档相比，290 张改对、245 张改错。计时只读整图周期，模型和输入分辨率一同改变。
