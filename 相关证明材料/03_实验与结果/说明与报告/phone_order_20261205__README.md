# 按音素先后顺序识别短促 `yes`

## 音素训练与整数实现

从 AMI 的人工词位和官方自动音素标注中，取词文本一致、时段重合且词位差在 110 ms 内的发音来训练。给 `/j/`、`/ɛ/`、`/s/` 和其余声音单独标注。23 路 AMI 训练录音得到 53,711 个有监督帧，包括 356 次收音中的 `yes`、1,224 次 `yeah`、76 次 `guess`、38 次 `less`、21 次 `yep`。同一场的耳麦和阵列作为同一组，计数包括两路各自的收音。训练数据仍保留重叠说话和远场声音。自动音素的原始说明（https://groups.inf.ed.ac.uk/ami/corpus/annotationpresent.shtml） · 音素时刻检查（../short_landmark_20261205/inspect_ami_phones.py） · 训练用录音和计数（fit_rows.json）

每个声学帧为 16 个 INT8 值。池化前对三个音素各执行一次 `VDOT8`，再在 120 ms 和 180 ms 两种间距下找先后顺序。每种顺序取三个音素中最低的分数，由最佳时间位置修正原 `yes` 分数。两种间距共覆盖训练中时刻可用的 43 个短词和开发中的 10 个短词。只用 120 ms 间距时分别覆盖 35 个和 7 个。保留现用 15 ms 词尾分支作为独立的高频补充。特征输入字节数、FPGA 配置和触发网络均与对应的词尾对照相同。RISC-V 实现（../../../../01_设计源码/sw/kws/kws_temporal.h） · 整数参考（../../../../02_验证与工具/tools/kws_temporal.py） · 流式音素序列研究（https://research.google/pubs/streaming-small-footprint-keyword-spotting-using-sequence-to-sequence-models/）

在两层逐点卷积输出上分别训练音素分类，加做同时采用整词和音素监督的训练。四套权重用同一训练和开发划分。为了留出 `IN1009`，训练排除了有共同说话人的 `IN1008`，也在同一划分对原 15 ms 词尾分支重训。新音素模型只和这个词尾分支融合。已发布的 15 ms 配置另做使用对照，其中的词尾训练曾见过 `IN1009` 的说话人。六份测试录音本身均未用于本轮训练与选参。会议划分（meeting_plan.json） · 训练代码（fit_phone_order.py） · 冻结权重与开发记录（frozen_models）

开发选择先满足三份混噪验证录音及逐房间的误触发限制，再比较短词、全部目标及混噪命中。开发选中第一层逐点卷积上的音素分类，会议短词、目标数和误触发均持平，两份混噪验证录音各多认对一个词。固定选择后，四套模型才在六场新录音复算。全部 68 个目标和其中 12 个短词均未命中，误触发与同划分的词尾对照相同。原混噪为 71 / 192、混噪 28 / 96，误触发为 6 次和 0 次。独立录音电脑整数结果（integer_comparison.csv） · 开发入选配置（chosen_model.json）


## 新录音实板对照

六场新阵列录音合计 49,872 窗，原混噪 9,313 窗。已发布的 15 ms 重训、同说话人划分重训及入选音素分支分别在 PYNQ-Z2 上运行 59,185 窗。每版的 710,220 个分类分数与全部触发结果均逐项由电脑定点复算核对。特征在电脑提取，RISC-V 执行分类和触发，时钟 30.303 MHz。逐房间实板结果（board_by_room.csv） · 逐录音结果及周期（board_by_recording.csv） · 原始逐窗输出（board_records.zip）

| 房间 | 真实 `yes` | 其中短词 | 已发布 15 ms 命中 / 误触发 | 同划分重训命中 / 误触发 | 音素分支命中 / 误触发 |
|---|---:|---:|---:|---:|---:|
| Idiap | 38 | 9 | 0 / 6 | 0 / 6 | 0 / 6 |
| 爱丁堡 | 8 | 1 | 0 / 3 | 0 / 3 | 0 / 3 |
| TNO | 22 | 2 | 0 / 2 | 0 / 2 | 0 / 2 |

同划分的词尾对照和音素分支在原混噪录音均为 71 / 192、混噪 28 / 96，误触发 6 次和 0 次。已发布 15 ms 配置为 72 / 192、混噪 29 / 96，误触发 6 次和 0 次。相对同划分词尾对照，音素分支只改变了 91 个窗口的 `yes` 分数，最大提高 3 分，触发时刻全部相同。平均每窗增加 1,313 个 RISC-V 周期，约 43.3 μs，固件增加 608 字节。音素分支保留为研究配置，赛用设置沿用已验收版本。分类分数变化（changed_scores.json） · 短词逐个得分（short_trigger_scores.csv）

另取原混噪前 32 秒从正常入口用板上 ARM 提取特征，125 窗的 1,500 个分数、触发时刻和 RISC-V 周期逐项等于完整实板复验的前 125 窗。正式构建的七个图像和语音输入配置及固件文件均与已发布文件逐字一致。正式构建结果（default_files.txt）

## 50 ms 取窗复查

对这批 12 个短词逐个在原终点和 50 ms 的五种窗口相位重算。确认仍使用各相位相隔 250 ms 的历史。在完整会议上，各相位触发后共用原 1,250 ms 抑制时间。原相位的 33 个短词窗口与实板分类分数一致。50 ms 取窗使曾将 `yes` 单独排第一的短词从 4 个增到 7 个，完整会议复算新增 `TS3003b` 中一个 240 ms 的短词，TNO 两场误触发仍为 2 次。Idiap 误触发从 6 次增到 13 次，爱丁堡从 3 次增到 5 次。原混噪命中从 71 / 192 到 89 / 192，混噪从 28 / 96 到 36 / 96，两类误触发由 6 次、0 次到 14 次、0 次。50 ms 的结果来自完整录音的电脑整数复算，现有赛用配置继续用 250 ms。短词逐词相位（fine_phase.csv） · 完整录音逐项对照（hop_comparison.csv） · 取窗复算程序（../../../../02_验证与工具/tools/measure_kws_hop.py）

## 复跑

从源码根目录执行。`$work` 存放六场会议的 `audio` 子目录和原始逐窗输出，会议顺序与 会议划分（meeting_plan.json） 相同，混噪录音最后提交。`$mixed` 指向原混噪录音和人工词位目录。`$ami`、`$icsi` 分别指向两套公开人工标注。把 实板输出（board_records.zip） 解压到 `$work` 即可复算。

```powershell
$study = '03_实验与结果/results/bench/phone_order_20261205'
$candidate = "$study/frozen_models/frozen_phone/pw1"
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -KwsEventsBundle $candidate -OutputDirectory "$work/rebuilt"
Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/speech_frication_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/speech_frication_30mhz/epv32_pynq.hwh' -Destination "$work/rebuilt/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -SpeechBundle $candidate -OverlayDirectory "$work/rebuilt/shared" -OnDevice -VerifyDevice
python -B "$study/compare_board.py" --work $work --out $work --ami $ami --icsi $icsi --mixed $mixed --evaluation "$study/computer" --candidate pw1
python -B 02_验证与工具/tools/measure_kws_hop.py --ami $ami --icsi $icsi --meeting-plan "$study/meeting_plan.json" --bundle "$study/frozen_models/frication_control" --audio "$work/audio" --command-test $mixed --hop-ms 250 50 --fixed-history --out "$work/hop"
```

