# 早期工程重建与道路评分

正式包名为 `端侧神经网络加速芯片_决赛优化版_20261212.zip`。本目录保留前期工程的构建程序、历史计时与评分材料。决赛报告、PPT、视频、演示入口和当前数据请打开决赛说明（../../../finals/README.md）。本页后文提到的原报告与结果均指当时版本。

包内首页的「离线复算道路请求」使用第 18 天交付说明引用的 242 条原始实板记录，可生成 `性能汇总.md` 和 `性能汇总.csv`。三种位流、正式道路模型和默认单框沿用第 17 天验收版本。道路性能表与分组说明（request_optimization/README.md#交付说明引用的实板数据）

解压后可直接复跑自定义指令专项。通用程序核对 7/7，覆盖 19/20 条指令。生产固件实际执行 `VREQ4.RELU` 256 次，逐次核对 128 位写回、最终十类分数和串口输出。通用和生产各覆盖 19/20，完整运行合计覆盖 20/20。专项检查逐次比较写回及指令计数，结果摘要记录实际运行配置与合计来源。专项启动、单独生产模式和结果位置（../day12_vreq4_relu/README.md#复跑）

同固件、同输入在 PYNQ-Z2 上对比时，36 项只读权重缓冲使第二层由 19,123 降至 17,395 周期，整图由 36,504 降至 34,776 周期。每图少 1,728 周期，对应 432 次命中各少 4 周期。芯片周期、普通文件整请求计时和识别质量分别记录。板端周期对比（../day13_board_validation/README.md） · 权重读取仿真（../day12_conv2_weight_buffer/README.md）

本次修订纠正可选 `Detail` 返回的原图矩形。正式 `Aerial` 自动框可原样交给手工 `-RoadBox`。在同一批 333 个手工标注框上，旧手工 Legacy 认对 20 个，第 5 天原图 1.24 倍取景认对 34 个，Replay 认对 35 个。两张实板坐标、三种取景命令和 17 个卡车归因（detail_revision_20261210/README.md）

打包程序关闭临时压缩包，重新打开核对首页和重建命令，通过后替换目标包。发布程序随后核对压缩内容并写出包外回执。

第 17 天修正普通入口逐框时间。批量返回的 `board_request_ms` 从同一次批量写入前开始，逐框 `elapsed_ms` 为准备时间加截至该框的批量时间；逐次提交时 `board_request_ms` 是每次独立调用耗时，`elapsed_ms` 累加各次等待。`whole_request_ms` 仍从打开图片直接计时到全部答复完成。性能脚本接受外部原图目录和本次输出目录，逐对象核对像素、原图框、十分数、预测和道路状态，并按有效框数分组，单独统计分类次数。功能仿真计数由现有检查表生成：current12 18/18，current10 7/7。

采用决定见 DECISIONS.md（DECISIONS.md），当前核对见 verification.json（verification.json）。第 17 天包外验收回执由工作区 `03_开发复现/第17天交付验收_20261208/` 保存，不写回压缩包。

## 第 16 天结果

| 项目 | 结果 |
|---|---|
| 换目录复跑 | 板端脚本从自身位置推导工程根，不再假定目录名；合法 E 盘输入按实际来源文件核对；顶层 `-RunBitstreams -RunBoard` 调用三份新位流的 96 项比较 |
| 输出约定 | 单框与多框 `selected_box` 均为五项，保留真实定位置信度；像素坐标仍为四项；中文状态严格按 UTF-8 保存 |
| 重复同图 | 24/24 组第二次请求变快，中位 12.0799→4.4073 ms，P95 13.1707→5.2241 ms，十分数一致 |
| 多框提交 | 默认在同一连接顺序提交，36 组中 31 组变快，中位 18.6890→15.4171 ms，P95 28.9609→24.2990 ms，十分数一致 |
| 冻结夜间样本 | 18 帧、108 行逐字段复现；生产夜间独立分对 2/4/5，普通航拍 3/5/6；N04043 错误框 2/4/5，默认继续单框 |
| 报告 | 摘要 200 个汉字，测试及总结 1,261 个汉字；Word、Markdown 和附件同步 |

详细测量见 request_optimization（request_optimization/README.md），冻结评估见 night_frozen_evaluation（night_frozen_evaluation/summary.md），报告检查见 report（report/report_fix_checks.json）。

## 第 15 天原始工作

本轮先修复第 14 天验收发现的四个交付问题，再补齐新位流航拍测量、八来源周期、可选多框和独立夜间序列。正式道路模型与三项芯片优化保持不变。

## 已完成

### 普通入口

三个发布目录的 `weight_buffer.json` 现在统一记录 `input_size`、`reference_model`、`image_model` 和 `prefer_resident`。普通图片、批量测试、道路入口和 server 都读取同一配置；旧目录沿用原参考模型逻辑，显式 `--image-model-dir` 仍可覆盖。

| 发布目录 | 输入 | 参考模型 | 加载方式 |
|---|---:|---|---|
| image_night12_wbuf36_resident_30mhz | 12×12 | vehicle_selected | resident.bin |
| image_night12_wbuf36_independent_30mhz | 12×12 | vehicle_selected | image10.bin |
| image10_wbuf36_resident_30mhz | 10×10 | cifar10x10_20261204 | resident.bin |

三档均已通过普通入口实板复跑：每档一张普通图加同一组 32 张带标签图，320 个十分数均与整数参考一致。current12 常驻、独立和 current10 常驻的 32 张平均周期分别为 34,783.25、34,773.25、21,296.44。道路单框、图像转关键词和可选三框也已实跑。入口说明与真实输出（entry_validation/README.md）

### 位流重建

`build_candidate.py` 现在实际使用 `--base`，并新增 `--rtl-root`、`--board-files`、`--result-root` 和 `--no-stage`。第 15 天入口从包内生产 RTL、板卡描述、构建脚本和发布固件取材，记录每个复制文件的原始路径、目标和 SHA-256，不使用旧 E 盘实验副本。Windows 长路径通过 `subst` 短路径处理。Vivado 2026.1 实际完成三档构建，33 ns 下 WNS/WHS 为 +1.366/+0.027、+1.068/+0.021、+1.627/+0.075 ns，LUT/FF/LUTRAM/BRAM/DSP 与第 14 天一致。current12 功能仿真 18/18、current10 7/7；三份新位流各在板端跑 32 张，与已验收发布位流的十分数、三层周期和整图周期 96/96 项逐图一致。构建说明（bitstream_rebuild/README.md）

### 道路与航拍评分

新增共享 vehicle_matching.py（../../../../../02_验证与工具/tools/vehicle_matching.py）。道路按图像、组合和标注编号关联 IoU，航拍先做一对一几何匹配再判断车型。道路 152 条逐图、624 条逐目标结果逐字段复现；NAT 两配置仍各 4/24。标注原序、倒序和按编号排序的逐图归属、轨迹和车型结果差异均为 0。评分核对（scoring/validation_summary.json）

### 新位流航拍联合测量

同一批 12 张 NAT 原图，旧夜间独立、新夜间独立、新夜间常驻的送板像素、选框、十分数和道路状态全部一致。新独立整图 34,772–34,780 周期，新常驻 34,782–34,790，旧独立 36,500–36,508。每档 5 轮连续请求，新常驻整请求中位 23.966 ms、P95 27.162 ms；电脑准备中位 19.419 ms，其中定位 10.208 ms；板端请求中位 4.350 ms；芯片计算中位 1.148 ms。逐图与耗时（joint_measurement/README.md）

### 八来源大样本

同一冻结输入 23,645 张、12×12 单遍、新夜间常驻，正确数仍为 12,863，十分数与旧归档逐项相同。整图平均 34,783.579 周期、中位 34,784、P95 34,788；旧版平均 36,511.579、P95 36,516。每图正好少 1,728 周期，平均减少 4.73%。64 张同输入旧/新独立配对也每张少 1,728 周期。逐来源结果（timing/README.md）

### 可选多框

`RoadPreparation(max_objects=1/2/3)` 和 `prepare_objects` 已接入正式入口的 `--road-max-objects`，默认 1，旧协议不变。12 帧主机评估中，全部原始候选覆盖 15/24，有效候选覆盖 14/24；去重前 1/2/3 框覆盖 4/7/10，送十分类认对 2/5/6。旧单框中心优先规则认对 4/24。局部搜索触发 5 帧、增加 20 次定位前向，新增认对 0、新增无车误报 0，因此不接入正式入口。多框评估（multi_object/README.md）

### 参赛报告

摘要、测试正文、Markdown 真源和 Word 已同步。正确原图框下紧裁 20/333、夜间 5/225，1.24 倍取景 34/333、夜间 10/225；74 个夜间开发目标中 9 个有合适候选、5 个选中、0 个车型正确。旧版大样本平均、新版同输入大样本平均/P95 和 12 图整请求时间已分列。报告修正记录（report/报告修正记录.md）

## 新增夜间序列

第一轮按完整官方序列划分了 4 个开发序列和 5 个独立评估候选序列，共 20 帧。第二人复核接受 8 个序列、18 帧、37 个车辆框（35 汽车、1 公交、1 卡车）；N05007 因背景可见停放汽车而整序列拒绝。冻结开发序列为 N02044、N04014、N04042、N08003，独立序列为 N02054、N04043、N08019、N09001，双方与 day14 冻结序列零交集。接受帧为 10 张有车、8 张无车。道路负序列仍只有 N04042 一个，未达到首批 5 个的目标，也没有用有车图或步道图充数。补扫又核对了 80 个候选片段、264 张原帧，没有新增可确认的道路负序列。复核结果（night_sequences/review_summary.json） · 补扫记录（night_sequences_extra/README.md）

## 复跑

从解压包根目录执行。默认重建只需包外 12 张 NAT 原图。`$workspace` 指向存放正式包和复现数据的工作区，`$work` 是本次新建目录。MIO、TrafficNight、BDD、AeroVision、八来源冻结数组和板卡登录文件用于相应可选专项。

```powershell
$workspace = Read-Host '填入同时包含 02_正式提交 和 03_开发复现 的工作区路径'
$archive = Join-Path $workspace '02_正式提交/端侧神经网络加速芯片_决赛优化版_20261212.zip'
$baseWork = [System.IO.Path]::GetTempPath()
$work = Join-Path $baseWork ('rv_' + [guid]::NewGuid().ToString('N').Substring(0,8))
$nat = Join-Path $workspace '03_开发复现/航拍样本/final_images'
$release = './03_实验与结果/results/bench/night_road_next10/day15_release'
& "$release/rebuild_release.ps1" -Archive $archive -Unpack "$work/source" -Rebuild "$work/build" -UavDataRoot $nat
```

默认流程重建四档固件、运行 AutoTile 40 项、重算道路和冻结夜间评估。三档位流与板端对照为可选复跑。各项单独运行时沿用上述变量。

```powershell
python -X utf8 -B "$release/entry_validation/validate_entries.py"
python -X utf8 -B "$release/scoring/validate_scoring.py" --data-root $nat --out "$work/scoring"
python -X utf8 -B "$release/scoring/evaluate_frozen_night.py" --out "$work/frozen"
python -X utf8 -B "$release/request_optimization/validate_outputs.py" --data-root $nat --out "$work/request_output"
```

板端联合测量与八来源周期对照使用本机登录文件和当前数据根目录。

```powershell
$data = Join-Path $workspace '03_开发复现/当前复现输入'
$credential = Join-Path $workspace '04_本机运行/本机配置/board-ssh.xml'
$eightSources = Join-Path $data 'epv32_cifar102_adaptation/all_sources.npz'
& "$release/joint_measurement/run_measurement.ps1" -DataRoot $nat -CredentialPath $credential `
  -OutputDirectory "$work/joint" -Repeats 5
& "$release/timing/run_eight_sources.ps1" -Data $eightSources -CredentialPath $credential `
  -OutputDirectory "$work/eight_sources"
```

重新采集同版本逐次与批量提交耗时需要 PYNQ-Z2、板卡连接配置和 12 张 NAT 原图。正式统计使用普通负载两轮、多框四轮，共 48 对多框请求；若改为 `--multi-rounds 3`，则有 36 对。`--data-root` 指向外部原图目录，测量和分析的 `--out` 均指向本次结果目录。

```powershell
$outDir = Join-Path $work 'road_measurement'
$login = Import-Clixml -LiteralPath $credential
$savedUser = $env:EPV32_DEMO_USER
$savedPassword = $env:EPV32_DEMO_PASSWORD
try {
  $env:EPV32_DEMO_USER = $login.UserName
  $env:EPV32_DEMO_PASSWORD = $login.GetNetworkCredential().Password
  python -X utf8 -B "$release/request_optimization/measure_requests.py" `
    --data-root $nat --out $outDir --rounds 2 --multi-rounds 4
} finally {
  $env:EPV32_DEMO_USER = $savedUser
  $env:EPV32_DEMO_PASSWORD = $savedPassword
}
python -X utf8 -B "$release/request_optimization/analyze_requests.py" `
  --out $outDir
```

分析命令同时写出 `paired_analysis.json`、`性能汇总.md` 和 `性能汇总.csv`，不需要调用包外脚本。中文表将多框和连续不同图的差值标为“批量减逐次”，将同图立即重复的差值标为“第二次减首次”，并按有效框数和 `repeat_index` 分别报告中位数、P95、定位次数和候选命中次数。包内 第 17 天四轮历史表（request_optimization/results_day17_four_round/性能汇总.md） 与 第 18 天四轮历史表（request_optimization/results_day18_four_round/性能汇总.md） 已按这一口径从原始逐请求文件重算。

采集当前五种普通入口输出。此命令连接板卡，将单框、三框逐次、三框批量、未定位、图像→关键词→图像五份日志写入本次结果目录下的 `board_outputs`。板卡配置路径按本机位置替换。

```powershell
& "$release/request_optimization/run_board_outputs.ps1" `
  -Photo "$nat/00967_NAT2021_test_N01008_0_t0000.jpg" `
  -CredentialPath $credential `
  -OutputDirectory "$outDir/board_outputs"
```

核对本次五种普通入口输出。此命令不连接板卡，读取上一命令写入的同一日志目录，并将核对结果写回本次结果目录。

```powershell
python -X utf8 -B "$release/request_optimization/validate_board_logs.py" `
  --logs "$outDir/board_outputs" `
  --out "$outDir/board_output_validation.json"
```

包内 `03_实验与结果/results/board_outputs` 与 `03_实验与结果/results/board_outputs_day17` 保留作历史归档；当前复跑不使用两个脚本的不同默认目录。

可选的 Vivado 重建与三份位流的 96 项板端比较使用新的输出目录。`-EightSourcesData` 传入本机冻结数组。

```powershell
& "$release/rebuild_release.ps1" -Archive $archive -Unpack "$work/board_source" -Rebuild "$work/board_build" `
  -UavDataRoot $nat -EightSourcesData $eightSources -CredentialPath $credential -RunBitstreams -RunBoard
```

报告内容核对命令以及两项道路专项的输入位置见各自说明。报告（report/报告修正记录.md#2026-12-11-工程复现修订） · 四种取景及卡车对照（detail_revision_20261210/README.md）

## 范围与待确认

- 12 张 NAT 图的分阶段时间对应道路定位和分类。八来源普通入口整请求使用另一批 23,645 个文件，计时已随包提供。
- 第 18 天资料（../day18_same_segment_night_closure/README.md）是 7 段 33 帧，其中 12 帧确认无车、0 次误报。另计较早的纯无车道路 N04042 后，含无车参考的道路合计 8 段。
- 局部高分辨率搜索和置信度排序三框保留为可选实验，默认道路入口仍为单框。
