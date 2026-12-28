# 普通道路请求输出与耗时修正

本轮只改已有道路入口的连接内提交和重复照片准备，没有新增模型、类别或网络服务。正式道路仍默认单框，多框可选 2/3 框；多框默认在同一连接上顺序提交。

## 交付说明引用的实板数据

results_release_measurement/per_request.csv（results_release_measurement/per_request.csv） 原样保存第 18 天按发布命令实板复跑的 242 条请求，共 228,955 B。按包内首页「离线复算交付成绩」执行，分析程序从该文件生成 `性能汇总.md` 和 `性能汇总.csv`。另外两份四轮数据各自对应第 17 天归档测量（results_day17_four_round/README.md）和第 18 天独立验收测量（results_day18_four_round/README.md）。

逐次和批量提交各有 24 对同图立即重复请求，其中 10 对有效单框、14 对整图回退。每种方式的 24 次首次请求均执行定位，24 次第二次请求均复用候选。下表只统计有效单框，按同图、同轮、同提交方式逐对计算第二次减首次，再取差值中位数。

| 提交方式 | 首次整请求中位数（ms） | 第二次整请求中位数（ms） | 第二次减首次的配对差值中位数（ms） |
|---|---:|---:|---:|
| 逐次 | 28.19355 | 5.35125 | −22.52400 |
| 批量 | 28.05800 | 5.77150 | −22.27840 |

多框实验按有效框数 0、1、2、3 分组，分别有 28、0、8、12 对。0 框执行一次整图分类。连续不同图实验另有 10 对有效单框。

## 输出约定

- `road.selected_box` 统一为归一化中心 x、y、宽、高和定位置信度五项。
- `road.selected_box_pixels` 保持原图像素坐标四项。
- 多框保留各自真实置信度；同一张图的候选像素坐标列表只转换一次。
- 无合格候选时只做一次整图回退分类，状态为 `未定位`，最终报车数为 0。
- Python 与 PowerShell 之间统一使用 UTF-8，真实日志中的 `汽车`、`车型未确认`、`未定位` 原样保存。

真实 N01008 多车图的单框与三框可以选到不同几何框，双方均保留五项定位置信度。三框的定位置信度为 0.826444、0.752388、0.723660。N04014 未定位图只分类一次，不报车。图像、关键词、图像切换后，两幅图像的三框十分数逐项相同。

## 同版本配对测量

`measure_requests.py` 只使用 `--data-root` 指定的外部原图目录和 `--out` 指定的本次结果目录。目录内没有 `frames.csv` 时按相对路径排序；有 `frames.csv` 时按其中 `local_image` 的顺序读取，并以文件名在外部目录内定位图片。脚本不读取工作区兄弟目录中的原图，也不读取脚本旁旧结果。

当前版本创建两个独立的 `RoadPreparation` 对象，分别用于 sequential 和 batch。两者使用同一图片顺序、同一 PYNQ-Z2 连接、30.303 MHz 时钟、同一夜间常驻位流和 image10 固件、`adaptive=False` 单遍推理、6 个定位线程。每个对象先各自预热，再按轮次交替执行；旧版对照只在提供 `--archive` 时运行，并写入 `historical_multi_object` 工作负载。

每次请求记录实际裁剪数、定位前向次数、候选缓存命中/未命中、解码与定位输入缓存计数、分类次数与遍数、准备时间、板端提交时间、整请求时间、逐框板端等待时间和固件装载次数。整请求从打开照片前开始，到最后一个板端返回结束；主机整数参考核对不计入请求时间。

逐对象输出签名包含 `pixels_sha256`、`selected_box_pixels`、`selected_box`、`scores`、`prediction`、`road_status` 和对象顺序。测量结束逐组比较这些字段，任何对象数量、字段或顺序差异都会使 `all_passed=false`。

`analyze_requests.py` 只读取 `--out/per_request.csv`，结果写回 `--out/paired_analysis.json`，并在同一目录生成 `性能汇总.md` 和 `性能汇总.csv`。有效框数从 `signature[].selected_box_pixels` 统计，分类次数按实际返回项数单独统计。多框按 0/1/2/3 个有效框分组，分别给出图片数、两侧分类与定位次数、中位数、P95、配对差值中位数和更快配对数；多框与连续不同图的差值定义为 batch 减 sequential，负数表示 batch 更快。同图立即重复按 `repeat_index=0/1` 拆成首次和第二次，按同图、同轮、同提交方式配对，差值定义为第二次减首次；表内同时列出每次序的定位次数和候选命中次数。关键词切换起点不同，只作功能记录。旧版到新版对照位于独立的 `historical_old_to_new` 段，不混入同版本结论。分析旧历史结果时同时保留顶层 `repeated_image`、`multi_object`、`different_images` 旧字段，供现有报告校验脚本读取。

## 逐框计时校验

`validate_outputs.py` 使用真实原图和无板卡 FakeBoard 调用正常入口，覆盖多框 sequential、多框 batch、两种提交方式下的图像→关键词→图像，以及无有效框的一次整图回退。

- sequential 第 i 框 `elapsed_ms = prepare_ms + 前 i 框 board_request_ms 之和`。
- batch 第 i 框 `elapsed_ms = prepare_ms + 本框 board_request_ms`，所有 batch 回复从同一批次起点计时。
- batch 最后一框 `elapsed_ms` 不得晚于 `whole_request_ms`，整请求还必须覆盖准备和板端提交时间。
- 同时检查对象数量、对象顺序、各框准备时间一致、单遍推理、调用次数、中文道路状态和无有效框输出。

## 复跑

在工程根目录执行以下命令。`EPV32_DEMO_HOST`、`EPV32_DEMO_USER`、`EPV32_DEMO_PASSWORD` 由现有板卡 PowerShell 入口提供；脚本不打印密码。正式统计显式使用普通负载两轮、多框四轮，对 12 张 NAT 原图产生 48 对多框请求；改成三轮的较短测量只有 36 对。测量、分析和输出约定检查均使用同一个本次结果目录。

```powershell
$repo = (Resolve-Path '.').Path
$data = 'D:/datasets/night_road_originals'
$outDir = 'E:/codexproject/day18_road_measurement'
python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/request_optimization/measure_requests.py" `
  --data-root $data --out $outDir --rounds 2 --multi-rounds 4
python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/request_optimization/analyze_requests.py" `
  --out $outDir
python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/request_optimization/validate_outputs.py" `
  --data-root $data --out $outDir
```

采集当前五种普通入口输出。此命令连接板卡，将单框、三框逐次、三框批量、未定位、图像→关键词→图像五份日志写入本次结果目录下的 `board_outputs`。板卡配置路径按本机位置替换。

```powershell
& "$repo/results/bench/night_road_next10/day15_release/request_optimization/run_board_outputs.ps1" `
  -Photo "$data/00967_NAT2021_test_N01008_0_t0000.jpg" `
  -CredentialPath 'D:/Desktop/全国RISC-V高水平创新及应用大赛-高校赛道/04_本机运行/本机配置/board-ssh.xml' `
  -OutputDirectory "$outDir/board_outputs"
```

核对本次五种普通入口输出。此命令不连接板卡，读取上一命令写入的同一日志目录，校验逐框公式、最后一框时间和返回内容，并将结果写回本次结果目录。

```powershell
python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/request_optimization/validate_board_logs.py" `
  --logs "$outDir/board_outputs" `
  --out "$outDir/board_output_validation.json"
```

`run_board_outputs.ps1` 默认写 `03_实验与结果/results/board_outputs`，`validate_board_logs.py` 默认读 `03_实验与结果/results/board_outputs_day17`，因此当前复跑显式指定路径。两处旧日志保留作历史归档。

`validate_outputs.py` 的 `--data-root` 可省略，此时递归使用包内 `day15_release` 目录，兼容默认主机流程。该目录需同时包含可定位车辆图和至少一张无有效框图。可用 `--multi-photo` 和 `--empty-photo` 明确指定这两张图，支持绝对路径；未指定时优先使用已知 N01008、N04014 文件名，否则在目录内查找。`measure_requests.py` 的 `--data-root` 仍为必填，避免误用包内旧图。

需要保留旧版到新版整体对照时，给测量命令加 `--archive <第15天研发包.zip>`。不提供该参数时只测量当前版本，不读取旧包。

本次测量目录包含 `per_request.csv`、`summary.json`、`errors.json`、`paired_analysis.json`、`性能汇总.md`、`性能汇总.csv` 和 `output_validation.json`。重新使用同一 `--out` 会覆盖这些本次结果文件。从已有逐请求文件重新生成分析 JSON 和两张中文表时运行 `analyze_requests.py`；只需从已有 `paired_analysis.json` 重新生成两张中文表时，运行同目录的 `summarize_performance.py --out <结果目录>`，该命令只读取这个目录中的 `paired_analysis.json`。

## 历史旧版到新版对照

以下数据来自旧版测量。`03_实验与结果/results/` 目录保存 254 行旧版到新版对照及当时的 22 列性能表，部分场景显示 0 对。交付成绩使用本页开头的实板数据。

| 使用方式 | 修改前中位/P95 ms | 修改后中位/P95 ms | 定位前向 | 结果 |
|---|---:|---:|---:|---|
| 连续不同图，单框 | 17.596 / 22.524 | 18.265 / 21.768 | 24 / 24 次 | 没有重复命中，不宣称稳定收益 |
| 同图立即第二次请求 | 12.080 / 13.171 | 4.407 / 5.224 | 24 / 0 次 | 24/24 组变快，配对中位减少 7.751 ms |
| 多框，旧逐框与新版顺序提交 | 18.689 / 28.961 | 15.417 / 24.299 | 36 / 36 次 | 31/36 组变快，配对中位减少 5.081 ms |

旧版多框共 36 次请求、60 次分类，每张图仍只定位一次。连续不同图 P95 略降但中位略升，属于测量波动范围，未据此增加其他优化。同图收益只发生在立即重复请求，不套用到连续不同图。旧版首次板卡连接 19.288 秒，含文件上传、位流装载和固件启动；两种主机准备各做一次未计入统计的预热。

本目录的完整请求 P95 只覆盖 12 张 NAT 图，不代表八来源逐张普通文件入口的 P95。八来源已有的约 398 张/秒是已准备输入的批量吞吐，测量范围不同。
