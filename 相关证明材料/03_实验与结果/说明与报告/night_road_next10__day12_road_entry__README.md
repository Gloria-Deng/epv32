# 第 12 天：道路输出、四组合复算与真实样例

## 结论

- 正常入口新增可选 `--road-output located`，默认 `legacy` 保持旧输出。新输出继续返回十个整数分数，另给道路状态、所选框和是否报车。
- 正常入口与离线评估共用 `02_验证与工具/tools/road_decision.py`。无有效框为“未定位”，有效框但十分类不是汽车或卡车为“车型未确认”，确认时才输出汽车或卡车。
- 152 张开发图和 38 张回看图重新执行四种组合。原口径无车图报车仍为正式 16/33、候选 23/33；双方都要求有效框后为正式 1/33、候选 4/33。
- 新口径在 152 张有标注开发图上，正式组合报车 40→36，候选组合 83→79，即各少报 4 张。少报不等于全部漏报；逐图总漏报分别为 116 和 73，未定位分别为 63 和 23。
- 道路模型不替换正式模型。新输出先作为可选研究行为交付，独立新序列结果仍缺。

## 输出含义

| 道路状态 | 条件 | 是否报车 |
|---|---|---|
| 未定位 | 当前定位器没有通过既有置信度和尺寸标准的框 | 否 |
| 车型未确认 | 有有效框，但十分类不是汽车或卡车 | 否 |
| 汽车 | 有有效框且十分类为汽车 | 是 |
| 卡车 | 有有效框且十分类为卡车 | 是 |

无有效框不能证明画面无车。手工框沿用调用方已经定位的含义，只判断车型；普通图像和语音不增加道路状态。

正常入口命令：

```powershell
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz `
  -RoadFraming Aerial -RoadOutput Located -InputPath $photo
```

默认不加 `-RoadOutput Located` 时，原有 `label`、`scores` 和打印结构保持不变。

## 四组合测量

| 组合 | 夜间分对/74 | MIO分对/108 | 开发有车图报车/152 | 新口径少报 | 开发未定位 | BDD误报/15 | Drone误报/18 | 原口径误报/33 | 新口径误报/33 | UAVDT分对/50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 正式定位＋正式分类 | 0 | 10 | 36 | 4 | 63 | 1 | 0 | 16 | 1 | 1 |
| 修正定位＋正式分类 | 0 | 14 | 36 | 0 | 23 | 2 | 0 | 17 | 2 | 2 |
| 正式定位＋道路分类 | 2 | 21 | 71 | 9 | 63 | 3 | 0 | 23 | 3 | 2 |
| 修正定位＋道路分类 | 2 | 34 | 79 | 4 | 23 | 4 | 0 | 23 | 4 | 2 |

表格由 road_table.md（road_table.md） 从逐图结果生成，机器可读数据为 road_metrics.json（road_metrics.json） 和 road_metrics.csv（road_metrics.csv）。正式与候选各 4 张新增少报见 missed_annotated_frames.csv（missed_annotated_frames.csv），无车图误报见 no_vehicle_reports.csv（no_vehicle_reports.csv）。1,520 条请求和 928 条逐目标结果按旧口径全部与第 11 天相同，见 legacy_replay_verification.json（legacy_replay_verification.json）。

## 三种真实输入

examples.json（examples.json） 使用正式定位器、正式十分类和同一道路决定代码，在本机整数参考模型上执行。它不是板端请求测量。

| 输入 | 十分类结果 | 道路输出 | 报车 |
|---|---|---|---|
| UAVDT `M0205_000362.jpg` | 汽车 | 汽车，给出所选框 | 是 |
| DroneVehicle `05942.jpg` 暗景 | 卡车 | 未定位 | 否 |
| 普通图像 `deer_test26.png` | 鹿 | 不增加道路状态 | 不适用 |

暗景样例说明：通用十分类仍可把整图判为卡车，但道路请求不会把这次整图回退当成已定位车辆。

## 包内模型与参考结果

- 修正定位器：`models/yolox_road_car2.onnx`，3,723,946 B，SHA-256 `bb821407a85282d42be05e162c12d4142571068f423f42d8501d305dce9136f8`。
- 开发集参考结果：`reference/newloc_frames.csv`，只保存比较程序实际读取的逐图分数和选框。
- 旧定位器、正式分类、道路分类头、原始清单和逐目标标注均在包内原有目录。

## 原始数据目录

`--data-root` 指向调用方准备的原始数据根，不读取包外固定开发目录。来源、版本和链接见 DATA_SOURCES.md（DATA_SOURCES.md）。需要以下相对位置：

```text
DataRoot/
  mio-official.tar
  traffic/photos/*.JPG
  bdd_images/*.jpg
  dronevehicle_night/empty_candidates/{test,train,val}/*.jpg
  uavdt_images/*.jpg
```

MIO 包也可用 `--mio-tar` 单独指定。程序只把本次需要的 MIO 帧解到 `--work-dir`。BDD100K 使用 Detection 2020 标注与图像；DroneVehicle 使用作者发布的 DroneVehicle-Night V2；UAVDT 使用官方 M test 图像和 `GT/*_gt_whole.txt`。第三方大数据不放进研发包。

## 复算

在工程根目录执行：

```powershell
./03_实验与结果/results/bench/night_road_next10/day12_delivery/run_road_evaluation.ps1 `
  -DataRoot E:/data/day12 -MioTar E:/data/day12/mio-official.tar `
  -Out E:/codexproject/day12_road_results -WorkDir E:/codexproject/day12_road_work
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day12_road_entry/road_output_examples.py --data-root E:/data/day12 --out E:/codexproject/day12_examples.json
```

四批评估共 190 张照片、1,520 次请求。首次和重复请求都实际重新定位、裁剪、量化和分类；模型初始化不计入单张请求。普通图像十类总分数的正式回归另由第 7 项交付检查保留。
