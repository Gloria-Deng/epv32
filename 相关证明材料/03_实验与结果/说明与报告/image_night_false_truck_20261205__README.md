# 夜间汽车误认卡车与取景补训

使用与现有夜景固件相同的 12×12 整数网络。在 TrafficNight 的两个既有训练日期，把定位框与人工标注配对，提取 269 个车框，其中汽车 253 个、卡车 16 个。两组训练各用同一辆车的人工框，再分别加入随机偏移的裁剪和定位器实际给出的裁剪。两组保留相同的日间训练、早期夜景训练和地面图像，分别从现用夜景权重和较早的侧向权重出发，训练预算相同。四套权重在开发照片上选定后才上板复测。 实取图像清单（training_regions.csv） · 开发结果（development.csv） · 难例采样研究（https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html）

新增 UAVDT 的 M0901、M0902、M1102 和 VisDrone 的 uav0000119 共 75 张无卡车夜景，另取 M1003 和 uav0000117，覆盖 4 辆真卡车及 31 张无标注卡车的照片。M1003 与旧录像同属 M10，属于新录像。uav0000117 在定位器公开数据的验证划分中。两段均没有用于本轮分类训练或挑选权重。 UAVDT（https://sites.google.com/site/daviddo0323/projects/uavdt） · VisDrone（https://github.com/VisDrone/VisDrone-Dataset） · TrafficNight（https://github.com/AIMSPolyU/TrafficNight）

| 实板结果 | 现用夜景 | 夜景起点加随机偏移 | 夜景起点加定位裁剪 | 侧向起点加随机偏移 | 侧向起点加定位裁剪 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧图选中并认对卡车，271 辆 | 64 | 62 | 63 | 61 | 58 |
| 旧图选中并认对汽车，462 辆 | 170 | 176 | 176 | 181 | 185 |
| 旧图无卡车照片板上判卡车，66 张 | 36 | 39 | 40 | 41 | 37 |
| 旧图无卡车照片确认卡车，66 张 | 12 | 14 | 13 | 15 | 13 |
| 新图选中并认对卡车，4 辆 | 2 | 2 | 2 | 2 | 1 |
| 新图选中并认对汽车，123 辆 | 45 | 46 | 46 | 47 | 48 |
| 新图无卡车照片板上判卡车，106 张 | 22 | 21 | 19 | 17 | 15 |
| 新图无卡车照片确认卡车，106 张 | 2 | 0 | 0 | 0 | 1 |

四套都降低了新图上的卡车误判。实际定位框训练在两个起点上都比配对的偏移裁剪少报卡车。旧图四套都增加误判并减少真卡车命中，因此继续使用原权重。新预留卡车只有 4 辆。报告中“选中并认对”要求取景中心落在人工标注内，板上原始车型分数最高类别与标注一致。“确认卡车”还要求电脑侧的定位候选达到现有的车型要求。无卡车按照片去重。一车一遍推理，五套第二层均为 28,381 周期。 按录像统计（board_by_camera.csv） · 分类变化（changed_predictions.csv） · 逐图实板输出（board_outputs.zip）

## 复跑

```powershell
$work = 'E:/codexproject/epv32_night_false_truck_20261205'
$study = '03_实验与结果/results/bench/image_night_false_truck_20261205'
$old = 'E:/codexproject/epv32_oblique_vehicles_20261205'
$night = 'E:/codexproject/epv32_night_vehicle_20261205'
$aerial = 'E:/codexproject/epv32_aerial_vehicle_20261205'
$tracks = 'E:/codexproject/epv32_oblique_track_20261205'
$selection = 'E:/codexproject/epv32_vehicle_selection_20261205'
$cifar = 'E:/codexproject/epv32_cifar102_adaptation'
$model = "$old/aerovision-full-fp32.onnx"
$active = '03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck'
$side = '03_实验与结果/results/bench/image_oblique_vehicle_20261205/weights/small_ordinary_plain_extra_side'
$road = 'E:/codexproject/epv32_vehicle_resolution_router_20261205/data'

python -B "$study/prepare_examples.py" --night $night --previous $old --uavdt $aerial --model $model --out "$work/examples"
python -B "$study/prepare_independent.py" --uavdt $aerial --tracks $tracks --model $model --out "$work/independent"
python -B "$study/prepare_independent.py" --uavdt $aerial --tracks $tracks --model $model --out "$work/independent_truck" --more-trucks "$selection/vis_val/annotations"
python -B "$study/fit_crops.py" --common "$aerial/training" --night-training "$night/views/training" `
  --examples "$work/examples" --road $road --cifar-training "$cifar/cifar102_split_train.npz" `
  --cifar-development "$cifar/cifar102_split_dev.npz" --start $active --start $side --out "$work/fit"
```

实测准备照片时使用 DirectML 适配器 1，通过 `--device 1` 选择。上板时给 `build_shared_inference.ps1` 传入 `-PrepareOnly -ReuseClassifierInput -ImageHighBundle`，再复制已用的夜景 `.bit` 与 `.hwh` 到新固件的 `shared` 目录。用 `run_shared_inference.ps1 -HighResolution -SinglePass -ImageModelDirectory` 指定同一套权重，分别测原回放和两批新照片。用 `compare_crops.py` 读取 `previous_权重名.csv`、`independent_权重名.csv` 和 `independent_truck_权重名.csv` 三组输出。现用权重以 `current` 命名。 夜景训练与照片来源（../image_night_vehicle_20261205/README.md） · 前次图像顺序（../image_vehicle_selection_20261205/README.md）
