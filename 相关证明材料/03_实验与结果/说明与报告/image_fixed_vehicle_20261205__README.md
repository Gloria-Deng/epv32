# 固定摄像头下的汽车与卡车识别

在同一套 12×12 INT8 推理结构上比较两种分类重训方法。PYNQ-Z2 使用实测 30.303 MHz。两种方法保留两层卷积与四区池化，一种更新汽车和卡车的分类权重，另一种只更新卡车。每个方法使用两套已有车载权重作为起点，同一模型前后逐张比较。

## 图片划分

| 用途 | 图片来源 | 张数 | 划分方式 |
|---|---|---:|---|
| 固定摄像头训练 | MIO-TCD | 1,080 | 汽车和卡车各 540 张，按主体面积三档等量抽取 |
| 选设置 | AAU RainSnow | 90 | Egensevej、Hjorringvej，汽车 64 张、卡车 26 张 |
| 实板复验 | AAU RainSnow | 182 | 另外五个路口，汽车 128 张、卡车 54 张 |
| 新来源实板复验 | Tallinn | 65 | 四个采集日期，汽车 45 张、卡车 20 张 |

MIO-TCD 的公开图片编号可找到原标注框。之前用于固定摄像头诊断的 156 个图号全部从训练排除。训练图按原图同框缩小后保持主体大部分可见，排除另一类大车辆占据相近面积的照片。MIO-TCD 只提供图片编号，AAU 则按路口分开。Tallinn 的列名是采集日期，其中包含多个采集段。AAU 同一采集段的同类入选帧至少间隔 24 帧，Tallinn 至少 60 帧。相同评估照片构造普通中心取景、自动定位及人工车框三个视图。人工车框用于判断误判成因。 MIO-TCD 作者资料（https://tcd.miovision.com/challenge/dataset.html） · AAU RainSnow 作者发布（https://doi.org/10.34740/kaggle/dsv/105294） · Tallinn 作者发布（https://zenodo.org/records/8301276）

用原 BDD100K 的 1,040 张训练照片及 CIFAR-10.2 训练部分的 4,000 张图保持其他拍摄环境和类别。用 AAU 两个开发路口的平均逐路口逐类别正确率选设置，并考虑 BDD100K、CIFAR-10.2 独立开发成绩的变化。只更新卡车时额外约束开发集 BDD100K 的汽车正确数。图像取景器仍使用原 416×416 模型和 26×26 主体、外侧保留场景的配置，板上输出十类。两组权重定好后再评估 Tallinn。 按拍摄位置划分的参考方法（https://wilds.stanford.edu/datasets/） · 重训代码（fit_camera_vehicle_rows.py）

## AAU 五个独立路口的实板结果

下表为现用可选车载模型及其双分类重训后的自动取景正确数。

| 路口 | 汽车 | 卡车 | 合计 |
|---|---:|---:|---:|
| Hadsundvej | 31→30 / 32 | 0→0 / 6 | 31→30 / 38 |
| Hasserisvej | 17→14 / 32 | 3→3 / 17 | 20→17 / 49 |
| Hobrovej | — | 3→3 / 6 | 3→3 / 6 |
| Ostre | 6→5 / 32 | 1→4 / 16 | 7→9 / 48 |
| Ringvej | 12→14 / 32 | 0→1 / 9 | 12→15 / 41 |
| 合计 | 66→63 / 128 | 7→11 / 54 | 73→74 / 182 |

同样的双分类重训从另一套起点出发，AAU 从 50 到 66 张，五个路口分别增加 0、5、0、6、5 张。跟现用可选车载模型直接比较，这一候选的卡车从 7 到 24 张，汽车从 66 到 42 张，整体少 7 张。在同一现用模型上，人工框取景的 55 张正确经双分类重训升到 70 张，而自动框整体只增 1 张，说明自动框和分类权重需要一起评估。 现用起点成对实测（small_pair.csv） · 另一训练起点实测（road_pair.csv） · 与现用车载版直接比较（road_against_release.csv）

## 新来源与只重训卡车的结果

以下只计实际可运行的自动取景。每行列的是固定模型在同一批图上的正确数。

| 模型 | AAU 合计 / 182 | AAU 汽车 / 128 | AAU 卡车 / 54 | Tallinn 合计 / 65 | Tallinn 汽车 / 45 | Tallinn 卡车 / 20 |
|---|---:|---:|---:|---:|---:|---:|
| 现用车载 | 73 | 66 | 7 | 24 | 15 | 9 |
| 现用起点，重训汽车和卡车 | 74 | 63 | 11 | 19 | 7 | 12 |
| 现用起点，只重训卡车 | 67 | 51 | 16 | 23 | 11 | 12 |
| 另一车载起点 | 50 | 36 | 14 | 29 | 19 | 10 |
| 另一车载起点，重训汽车和卡车 | 66 | 42 | 24 | 25 | 15 | 10 |
| 另一车载起点，只重训卡车 | 50 | 36 | 14 | 26 | 16 | 10 |

现用起点只改卡车后，AAU 新认对的 9 张卡车来自四个路口，原来认对的 7 辆卡车全部保留，同时 15 张原本认对的汽车改判为卡车。到 Tallinn 又多认对 3 辆卡车，汽车净少 4 张。提升卡车分数会让一部分正确的汽车失去第一名，即使汽车本身的分数逐张相同。两套起点的任何重训均未在 AAU 和 Tallinn 同时提高总准确率。现用车载权重继续用于运行入口，四套研究权重随包可复跑。 逐图分数和板上输出（board_captures.zip） · 完整汇总（board_totals.csv） · AAU 只重训卡车（small_truck.csv） · Tallinn 按日期对照（tallinn_small_truck.csv）

两批共有 20 张原本认对的汽车改判为卡车。按标注测算，它们在普通 12×12 取景中对应的车框面积中位数分别为 3.47 和 2.02 个输入像素。自动取景保留的标注车框面积均达八成。这批误判主要体现车类分数竞争，单独提高卡车分数会把仍然难分的汽车一起选进去。 车辆面积、自动框覆盖率与改判照片（truck_only_changes.csv）

六套固件各跑 3,562 个输入，包含 AAU 和 Tallinn 每张图的三个视图、旧道路来源的 821 张和 CIFAR-10.2 官方 2,000 张。21,372 次推理每张运行一遍，第二层均为 29,579 周期。各对照中，未参与训练的分类行返回的整数分数逐项相同，第一层卷积和池化分类周期也逐项一致。整网平均约 50,175 周期，常驻程序 22,552 字节，静态占用 29,668 字节。使用同一份 FPGA 配置。 板上输出（board_captures.zip）

## 独立解压目录验收

普通车载取景入口依次提交 Tallinn 汽车原图、短语音和同一张原图，返回 `automobile`、`yes`、`automobile`。两次图片均为 50,172 周期，十类分数也与整批实板输出一致。包内现用的 140 份 FPGA 配置和推理固件逐字节与上一版相同，AutoTile 的现有 29 项检查通过。 交替提交结果（unpacked_alternating.csv）

用正式连续语音配置从该独立目录重放同一段原混噪录音。总命中 68 / 192，混噪部分 28 / 96，两类误触发为 6 次和 0 次。9,313 个窗口的 111,756 个分类分数与每个触发决定均与电脑复算及上一次实板结果逐项一致。 原混噪复测结果（unpacked_original_mix.csv） · 逐窗实板输出（unpacked_original_mix.zip）

## 复跑

在工程源码根目录运行。MIO-TCD 原归档在上一轮定位对照目录。AAU 使用作者发布的标注和照片，Tallinn 只下载 ZIP 内所需标注和原图对应的字节区间。

```powershell
$study = '03_实验与结果/results/bench/image_fixed_vehicle_20261205'
$work = 'E:/codexproject/epv32_fixed_vehicle_20261205'
$prior = 'E:/codexproject/epv32_vehicle_resolution_router_20261205'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$routes = '03_实验与结果/results/bench/image_domain_train_20261205/weights'
New-Item -ItemType Directory -Force $work | Out-Null
curl.exe -fLsS 'https://www.kaggle.com/api/v1/datasets/download/aalborguniversity/aau-rainsnow/aauRainSnow-rgb.json?datasetVersionNumber=1' -o "$work/aau-rgb.json"
python -B "$study/prepare_mio_training.py" --archive 'G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar' --prior '03_实验与结果/results/bench/image_resolution_router_20261205/mio_photos.csv' --out "$work/mio"
python -B "$study/prepare_aau_photos.py" --annotations "$work/aau-rgb.json" --out "$work/aau" --partition development
$train = @('--mio', "$work/mio/training.npz", '--aau', "$work/aau", '--road', "$prior/data",
           '--cifar-training', "$shift/cifar102_split_train.npz", '--cifar-development', "$shift/cifar102_split_dev.npz",
           '--start', "$routes/small_ordinary", '--start', "$routes/road_ordinary")
python -B "$study/fit_camera_vehicle_rows.py" @train --out "$work/weights"
python -B "$study/fit_camera_vehicle_rows.py" @train --truck-only --out "$work/truck_weights"
python -B "$study/prepare_aau_photos.py" --annotations "$work/aau-rgb.json" --out "$work/aau" --partition evaluation
python -B "$study/prepare_tallinn_photos.py" --out "$work/tallinn"
python -B "$study/board_camera.py" prepare --camera-dir "$work/tallinn" --camera-source Tallinn --out "$work/tallinn_board"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_dashcam_30mhz -ImageTestPath "$work/tallinn_board/inputs.npz" -ImageResults "$work/tallinn_board/small_start.csv"
```

用 `02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle $weights -OutputDirectory $firmware` 构建候选固件。将 `03_实验与结果/results/pynq_z2/release_30mhz` 中的 FPGA 配置文件复制到 `$firmware/shared`，在同一批量命令中将 `-OverlayDirectory` 指向该目录，并用 `-ImageModelDirectory $weights` 逐张核对板上分数。用 `board_camera.py compare` 对两份逐图输出按来源、取景、路口和类别比较。原始照片按作者许可留在本地工作目录。
