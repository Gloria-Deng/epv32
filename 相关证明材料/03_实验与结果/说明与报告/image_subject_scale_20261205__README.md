# 小主体、多图源的图像识别

在固定 12×12 输入和单遍整数推理上比较四类照片。新训练加入真实背景和更小、偏离中心的主体，并为 CIFAR-10.2 车辆保留原有训练目标。测试始终输出原十类，用原来的照片裁剪和 FPGA 推理命令。

## 实板结果

本次新增 194 张 COCO 场景照和 470 张 Open Images 场景照。按主体框可见面积有 282 张小主体图和 382 张较大主体图。每套新权重在 11 个图源共 25,577 张照片上运行，12×12 平均约 50,176 周期，板内 1.656 ms。数据准备时，正常照片入口和批量入口的 286,848 个新增输入字节逐一比对一致。实板各类分数逐图通过整数软件参考的核对。逐图源结果（board/board_by_source.csv） · 按类别和主体大小拆分（board/board_by_subject_size.csv） · 实板逐图输出（board_per_image.zip）

| 图源或范围 | 10×10 默认 | 原 12×12 | 上版户外 | 居中合成 | 小主体合成 | 户外权重再训练 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10，10,000 张 | 6,140 | 6,072 | 5,971 | 6,059 | 6,074 | 6,037 |
| CIFAR-10.2，2,000 张 | 984 | 948 | 922 | 936 | 947 | 957 |
| NICO++ 户外，1,268 张 | 175 | 153 | 206 | 166 | 167 | 196 |
| 新 COCO 全景，194 张 | 30 | 41 | 43 | 43 | 38 | 44 |
| 新 Open Images 全景，470 张 | 145 | 135 | 159 | 143 | 154 | 158 |
| 两批新照片合计，664 张 | 175 | 176 | 202 | 186 | 192 | 202 |
| 其中小主体，282 张 | 36 | 43 | 50 | 46 | 46 | 49 |

缩小并移动训练主体后，相对居中合成，新照片合计多认对 6 张，小主体正确数同为 46。新 COCO 的小主体从 13 降至 11 张，新 Open Images 的小主体从 33 升至 35 张。新照片中的小卡车共 27 张，按来源分别有 10 张和 17 张。逐类别对照（board/board_by_class.csv）

从户外权重出发再训练后，CIFAR-10.2 多认对 35 张，两批新图片合计仍认对 202 张。CIFAR-10.2 的汽车从 99 升到 115，狗从 76 升到 94，卡车从 110 降到 102。NICO++ 正确数少 10 张，其中汽车多 5 张、猫少 4 张、狗多 1 张、卡车少 12 张。NICO++ 有 90 张卡车被判为汽车。赛用权重采用已验收的 10×10，原 12×12 和原户外版仍适用于各自的评估图源。误判类别和对应张数（board/board_by_class.csv）

三套实板使用的权重和头文件可在 weights（weights/） 查询。每套均可直接用 `build_shared_inference.ps1 -ImageHighBundle` 构建。第 2 轮户外再训练的选择已从开发集重新执行，所得三份权重和头文件逐字节一致。AutoTile 的 29 项现有检查全部通过。

## 训练与选取

- 使用 COCO 训练图片中已有的主体轮廓和去除主体后的背景。对照和小主体版逐张使用同一前景、同一背景，两组的训练图顺序、类别抽样和翻转一致。对照将主体最长边缩放为 24 像素并放在中心，小主体版在 32×32 训练画面中把最长边缩到 11–19 像素，再在可完整容纳主体的范围内改变位置。两个版本之后通过相同的面积缩放和量化进入 12×12 网络。训练代码（train_scales.py） · Copy-Paste 论文（https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_Segmentation_CVPR_2021_paper.html）
- 两个版本均保留 CIFAR-10、CIFAR-10.2、STL-10 原训练集的图片，以及已有 NICO++ 昏暗和草地照片。CIFAR-10 使用赛用 10×10 模型的分数作为软训练目标，CIFAR-10.2 使用已有的车辆优先 12×12 模型。分别从已有的混源 12×12 和车辆优先 12×12 出发配对训练。两组各训练 4 轮，在第 2 轮和第 4 轮检查整数模型。
- 只用开发集，比较同起点的训练后整套权重和 0.25、0.50、0.75 插值。以五个来源中最低的准确率变化排序，参照值为两个原模型在各开发来源上的较高正确数。小主体版首先确定所用起点、轮数和插值比例，对照采用完全相同的设置。仅在同一起点内插值。两个起点的第一、二层卷积权重余弦相似度约 0.078 和 0.005。参数选取（blend_scales.py） · 权重合并论文（https://proceedings.mlr.press/v162/wortsman22a.html）
- 首批 COCO 实板结果出炉后，另从已经验收的户外 12×12 权重出发训练三轮。用昏暗和草地训练图上的原户外分数约束更新，同时纳入车辆优先模型在 CIFAR-10.2 训练图上的分数。三轮权重的选择只使用上述开发集。在任何 Open Images 全景照片上计算分数前已选定第 2 轮。该组沿用同一 12×12 网络和单遍推理。

## 独立照片

COCO 官方验证集和 Open Images 官方测试部分的照片全部采用普通照片入口的中心方形裁剪保留场景。图片至少保留所选主体框的 85%，可见主体框占裁剪后面积的 1.6%–15% 时记为小主体，超过 15% 记为较大主体。排除其他目标类别占明显比例的图片。排除 COCO 中此前用过的图号，以及 Open Images 的已用图号和可比对的源照片编号。用缩略图和水平镜像另外排除与已用图像高度相似的照片。完整照片均通过普通入口和批量入口输入字节对照。COCO 选择和下载（prepare_full_scenes.py） · Open Images 选择和下载（prepare_open_scenes.py） · COCO 官方资料（https://cocodataset.org/） · Open Images 官方资料（https://storage.googleapis.com/openimages/web/download_v7.html）

完整对照保留原有的 CIFAR、STL、COCO 裁图、Open Images、CINIC-10 和 NICO++ 户外结果。赛用 10×10、原 12×12 和户外 12×12 在新全景照片上重新上板。新训练的三套权重各对完整图片序列上板，再按图源、类别和可见主体框面积汇总。使用同一份 FPGA 配置和 30.303 MHz 实测主频。合并输入与板上结果汇总程序（board_scales.py）

## 复跑

在源码根目录运行。把 `$cifar`、`$stl` 指向原工程的 CIFAR-10 训练数据、STL-10 九类训练数据。其余目录沿用前一次基于 CIFAR-10.2、COCO 和 NICO++ 的开发资料。

```powershell
$study = '03_实验与结果/results/bench/image_subject_scale_20261205'
$work = 'E:/codexproject/epv32_subject_scale_20261205'
$context = 'E:/codexproject/epv32_context_images_20261205'
$shift = 'E:/codexproject/epv32_cifar102_adaptation'
$coco = 'E:/codexproject/epv32_source_robustness_20261205'
$cifar = 'E:/codexproject/epv32_firmware_inference/cifar10-train.parquet'
$stl = 'E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz'
$input = @('--cifar',$cifar,'--stl',$stl,'--shift-train',"$shift/cifar102_split_train.npz",
           '--shift-dev',"$shift/cifar102_split_dev.npz",'--coco-dev',"$coco/coco_dev.npz",
           '--context-train',"$context/sets/train.npz",'--context-dev',"$context/sets/development.npz")
$starts = @{
    scale_general = '03_实验与结果/results/bench/image_resolution_20261205/mixed12'
    scale_vehicle = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
}
$seeds = @{ scale_general = 20261351; scale_vehicle = 20261352 }
foreach ($start in @('scale_general','scale_vehicle')) {
    foreach ($mode in @('center','scale')) {
        python -B "$study/train_scales.py" @input --coco-train "$coco/coco_train.npz" --initial $starts[$start] --cifar-teacher 03_实验与结果/results/bench/cifar10x10_20261204 --shift-teacher $starts['scale_vehicle'] --seed $seeds[$start] --mode $mode --threads 5 --out "$work/${start}_$mode"
    }
}
python -B "$study/blend_scales.py" @input --trials $work --general $starts['scale_general'] --vehicle $starts['scale_vehicle'] --out "$work/selected"
python -B "$study/train_scales.py" @input --coco-train "$coco/coco_train.npz" --initial 03_实验与结果/results/bench/image_context_20261205/outdoor_weights --cifar-teacher 03_实验与结果/results/bench/cifar10x10_20261204 --shift-teacher $starts['scale_vehicle'] --seed 20261353 --mode retain --epochs 3 --threads 5 --out "$work/retain"
python -B "$study/board_scales.py" select-retain --trials $work --out "$work/selected"
```

下载 Open Images 官方测试部分的边界框表和图片编号表，准备 COCO 和 Open Images 两份新测试。原 194 张 COCO 和 Open Images 的选择代码会验证普通上传入口的输入。

```powershell
New-Item -ItemType Directory -Force "$work/sets" | Out-Null
curl.exe -fLsS https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv -o "$work/sets/test-boxes.csv"
curl.exe -fLsS https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv -o "$work/sets/test-photos.csv"
$valCoco = 'E:/codexproject/epv32_image_20261205/instances_val2017.json'
$against = @($cifar,"$shift/all_sources.npz","$context/sets/train.npz","$context/sets/test.npz")
python -B "$study/prepare_full_scenes.py" --annotations $valCoco --out "$work/sets" --omit 03_实验与结果/results/bench/image_conv2_20261205/coco_partition.csv 03_实验与结果/results/bench/image_robustness_20261205/coco_train_partitions.csv --against @against
$against += "$work/sets/full_scene.npz"
python -B "$study/prepare_open_scenes.py" --classes "$coco/oid_classes.csv" --boxes "$work/sets/test-boxes.csv" --metadata "$work/sets/test-photos.csv" --out "$work/sets" --omit 03_实验与结果/results/bench/image_resolution_20261205/open_images_manifest.csv 03_实验与结果/results/bench/image_robustness_20261205/open_images_manifest.csv --coco-metadata "$coco/instances_train2017.json" $valCoco --against @against --count 72

$prior = '03_实验与结果/results/bench/image_context_20261205'
python -B "$study/board_scales.py" prepare --previous "$context/board/board_inputs.npz" --previous-ranges "$prior/board_ranges.csv" --coco "$work/sets/full_scene.npz" --open "$work/sets/open_full_scene.npz" --out "$work/board"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath "$work/board/fresh.npz" -ImageResults "$work/board/default.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_resolution12_30mhz -ImageTestPath "$work/board/fresh.npz" -ImageResults "$work/board/original.csv"
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_context_30mhz -ImageTestPath "$work/board/fresh.npz" -ImageResults "$work/board/outdoor.csv"
foreach ($mode in @('center','scale','retain')) {
    & ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -WideConv2Tile three-rows -ImageHighBundle "$work/selected/$mode" -OutputDirectory "$work/board/$mode"
    Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/release_30mhz/epv32_pynq.hwh' -Destination "$work/board/$mode/shared"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -ImageModelDirectory "$work/selected/$mode" -OverlayDirectory "$work/board/$mode/shared" -ImageTestPath "$work/board/combined.npz" -ImageResults "$work/board/$mode.csv"
}
python -B "$study/board_scales.py" summarize --ranges "$work/board/evaluation_sources.csv" --archive "$prior/board_per_image.zip" --groups "$work/board/fresh_groups.npz" --captures "$work/board" --out "$work/summary"
```
