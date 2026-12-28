# 道路检测器汽车类别修正与复现

第 2 轮是本地开发采用的模型。需要第 3 轮对照时，在工作区根目录执行 `python -B ./04_数据与参考/data/恢复复现数据.py --group 道路与航拍原始资料 --original`。

同一套 416×416 YOLOX-Nano，读取本工程已有道路标注时将汽车从本地编号 0 转为 COCO 输出通道 2。公交车和卡车继续使用 5、7。原训练文件和十类分类器的编号有各自用途。修正发生在检测训练读取处，旧训练文件可直接使用。修正代码（yolox_road_labels.patch） · 取回训练数据（../../docs/复现数据.md）

## 实际使用的输入和选择方法

- 948 张训练图、152 张开发图。训练输入的汽车、公交车、广义卡车依次为 2,956、30、1,676 个，开发输入为 729、19、576 个。通过实际训练读取函数逐张计数。从 MIO、TrafficNight 各取一张组成训练批次，实际传给检测头的有效类别为 2、5、7。
- 起点使用原包的 `base_fused.pt`。随机取景和洗牌使用归档种子 20261207，3 轮、每批 8 张、AdamW 学习率 0.0001、CPU 6 线程。冻结主干，复用现有训练代码。广义卡车构成、图像、定位阈值、0.76 搜索区、单框选择、旧十类权重均沿用原实验。
- 第 3 轮用于与历史第 3 轮做等预算比较。原先写入训练程序的选择规则要求夜间对象召回增加且 MIO 对象召回至少持平，再按夜间、MIO 召回先后排序。这次三轮都达到入选条件，程序选中第 2 轮。先确定这两个用途，再分别计算道路结果。逐轮训练结果（training_log.csv） · 训练摘要（training_summary.json）
- 第 2、3 轮各选 5 张 MIO 和 5 张夜间开发图核对 PyTorch 和 ONNX，类别第一名差异均为 0，全部输出最大绝对差分别为 0.00007746 和 0.00010092 以内。随后各用 152 张图评估检测，再各用 152 张图交叉计算两种定位和两种分类。旧定位、旧分类的逐车结果用于对照。第 2 轮模型（epoch2/yolox_road_car2.onnx） · 第 3 轮模型（`epoch3/yolox_road_car2.onnx`） · 各组合的开发结果（道路组合结果.csv）
- 各轮的 `evaluation` 目录含候选框和逐目标损失，`combinations` 目录含四种组合的逐帧、逐目标结果。计时列沿用分段加和方式，完整请求耗时另列为后续开发。类别修正后的模型只用于研究。下游普通微调十分类在八来源的退步仍然存在。

## 在同一台机器上重新执行

从工作区根目录打开 PowerShell。先按 YOLOX 依赖说明（../第三方代码/README.md） 准备 Python 环境，再从网盘恢复当时的训练图和标注。命令将最新正式包解到本机训练目录，对解压副本应用类别修正。原始数据位置（../../docs/复现数据.md）

下面命令保留当时工作区的目录写法与 zip 解包流程，属历史记录。当前布局换算见工程根 README（../../../README.md） 的“历史脚本的路径映射”：01_项目源库_整合版即本工程根，复现与实验对应 experiments 与 data，板卡运行对应 03_实验与结果/experiments/PYNQ-Z2；正式包 zip 已不再单独存放，工程树即正式包内容。

```powershell
$projectDir = (Get-Location).Path
$workDir = Join-Path $projectDir '板卡运行/道路类别训练'
$sourceDir = Join-Path $workDir 'src'
$resultDir = Join-Path $workDir 'training'
$archivePath = (Get-ChildItem -LiteralPath './正式提交' -Filter '*道路框坐标修订版*.zip').FullName
$patchPath = Join-Path $projectDir '复现与实验/道路类别修正/yolox_road_labels.patch'
python -B ./复现与实验/恢复复现数据.py --group epv32_yolox_night_20261207 --to $workDir
Expand-Archive -LiteralPath $archivePath -DestinationPath $sourceDir
git -C $sourceDir apply $patchPath
Set-Location $sourceDir

$env:EPV32_YOLOX_DATA = Join-Path $workDir 'epv32_yolox_night_20261207'
$env:PYTHONPATH = Join-Path $projectDir '复现与实验/第三方代码/YOLOX'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$env:OPENBLAS_NUM_THREADS = '1'
$study = '03_实验与结果/results/bench/night_road_next10'
$detectDir = "$study/day4_yolox_finetune"
python -X utf8 -B "$detectDir/verify_dataset.py"
python -X utf8 -B "$detectDir/train_yolox.py" --epochs 3 --batch-size 8 --learning-rate 0.0001 --threads 6 --out $resultDir

foreach ($candidate in @('epoch_3', 'best')) {
    $candidateDir = Join-Path $workDir $candidate
    New-Item -ItemType Directory -Force -Path $candidateDir | Out-Null
    $modelPath = Join-Path $candidateDir 'yolox_road_car2.onnx'
    python -X utf8 -B "$detectDir/export_onnx.py" --checkpoint "$resultDir/$candidate.pt" --out $modelPath
    python -X utf8 -B "$detectDir/evaluate_finetune.py" --model $modelPath --out "$candidateDir/evaluation"
    python -X utf8 -B "$study/day7_combinations/run_combinations.py" --new-locator $modelPath --out "$candidateDir/combinations"
}
```

第 2 轮逐目标结果（epoch2/combinations/targets.csv） · 第 3 轮逐目标结果（`epoch3/combinations/targets.csv`） · 开发规则选择的第 2 轮训练权重（best_epoch2.pt）
