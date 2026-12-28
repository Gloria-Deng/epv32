# 连续语音跨房间实板验收

正式入口使用现用连续命令词配置。在新会场中，重新训练和限制词尾分数修正能减少误触发，当前实板结果没有显示跨房间的召回增加。命令词与会议录音分别按原标注逐词计分。

## 录音与说话人

主验收用了 AMI 的 ES2008d、ES2015d、IN1016、IS1007d、TS3005d、TS3006d，覆盖爱丁堡、Idiap 和 TNO。每场保留混合耳麦及一条桌面阵列音频。IS1007d 使用官方提供的 Array2-02。第四个房间来自伯克利 ICSI 的 Bed009，使用官方单声道混合音频。主验收含 31 名说话人、13 份完整录音。补充验收提前选定 ES2005b、IS1002c、Bmr003 的三份混合音频，含 14 名说话人。AMI 主验收和补充验收均按正式标注的全局人员编号排除与训练、开发和此前测量的交集。ICSI 两场使用各自段落标注的人员编号，人员互不重叠，均未用于模型选择。AMI 三个实际房间（https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml） · AMI 官方录音（https://groups.inf.ed.ac.uk/ami/download/） · ICSI 官方录音与词位（https://groups.inf.ed.ac.uk/ami/icsi/download/）

同一 AMI 目标词在两种麦克风分别计分。各配置处理相同的完整音频，误触发率的分母是扣除目标匹配区间后的音频时长。正常入口将连续特征送给板上 RISC-V 核，分类及触发判断在芯片执行，电脑逐窗独立复算。

## 主验收

以下每格表示「命中 / 误触发」。正式版为默认命令词设置。旧会议版为此前的词尾分支 20261251。新设置是从开发组选出的有界词尾修正。

| 房间 | 应匹配次数 | 正式版 | 旧会议版 | 新设置 |
|---|---:|---:|---:|---:|
| 爱丁堡 | 36 | 0 / 13 | 3 / 9 | 0 / 7 |
| Idiap | 36 | 2 / 38 | 2 / 24 | 2 / 30 |
| TNO | 42 | 0 / 7 | 0 / 9 | 0 / 7 |
| 伯克利 ICSI | 23 | 1 / 11 | 0 / 5 | 0 / 11 |
| 合计 | 137 | 3 / 69 | 5 / 47 | 2 / 55 |

各配置处理 139,531 窗，三套配置合计 5,023,116 个分类分数逐项一致，所有触发决定均与整数参考相同。在约 9.65 小时的无目标时段中，正式版、旧会议版、新设置分别为 7.148、4.869、5.698 次误触发/小时。旧会议版多认出的 3 个词都在爱丁堡的 ES2015d，并在 ICSI 少认出 1 个词。新设置减少 14 次误触发，少认出 1 个词。按录音实板结果（meeting_comparison.csv） · 按房间及每小时结果（room_totals.csv） · 板端逐窗分数与逐词输出（meeting_board_records.zip）

正式版的 137 个目标中，50 个至少一窗把 `yes` 单独排在首位。其余 87 个在匹配时间内没有进入首位。50 个中仍漏掉 47 个，其中 42 个最高触发分也未到候选线 56。全体 134 个漏词中，129 个在匹配时间内始终低于 56，继续缩短触发间隔能影响的范围有限。逐词分类分差与触发分（current_word_diagnosis.csv） · 分房间诊断（current_room_diagnosis.csv）

三份补充录音共 30 个目标词，正式版为 1 / 21，旧会议版为 0 / 24，新设置为 0 / 19。正式版唯一命中发生在 ES2005b。合计主验收与补充验收，按麦克风计 167 个目标，正式版、旧会议版和新设置分别为 4 / 90、5 / 71、2 / 74。三套配置各运行 175,596 窗，合计 6,321,456 个分类分数与 526,788 次触发判断均与电脑复算相同。补充录音实板计分（supplement_meeting_comparison.csv） · 补充录音板端逐窗输出（supplement_board_records.zip）

## 模型与触发设置

保留此前的词尾描述，同时比较带有词首过渡与高频尾音的四频带描述。混合训练使用七场旧会议和两份训练说话人的命令词长录音，选取 44,048 个窗口，其中 5,232 个目标窗。另用仅含会议的 35,613 窗对照，其中 1,553 个目标窗。开发组包含此前测过的会议和三间房里的新开发会议。三份开发命令词使用不同混噪编排，各自要求保持原命中、混噪命中及两类误触发水平。

入选设置使用此前第二个训练起点的词尾权重。正式分类的 `yes` 与最强竞争类分差处于 0–12 时，才用原来的两条 `VMAC4S` 修正 `yes` 分数。修正量限制在 −8 到 16。它在爱丁堡和 Idiap 的开发组分别多匹配 4、1 次。另一设置在分差 −6 到 24 时修正，修正量限制在 −6 到 6，两个开发房间分别多匹配 3、1 次。两套设置在打开独立验收结果前冻结。补充检查了 125 ms 步长和随录音变化的背景分数修正。更密的步长在开发上的命中持平，背景分数修正只在开发上带来少量提升，均作为电脑对照记录。两种分差范围的开发选择（selection_fit_pooled.json） · 逐房间控制误触发的选择（selection_fit_margin.json） · 125 ms 对照（dense_development.json） · 随录音变化的分数修正（adaptive_development.json）

新设置复用同一份 FPGA 配置。事件固件为 26,201 字节，较旧词尾配置增加 99 字节，片上保留 16,016 字节可用栈。四频带对照沿用同一个 32 字节输入区，正式 512 字节特征接口照常使用。训练与开发选择（../../../../02_验证与工具/tools/train_kws_crossroom.py） · 定点分数修正（../../../../01_设计源码/sw/kws/kws_suffix.h） · openWakeWord 的验证思路（https://github.com/dscripka/openWakeWord/blob/main/docs/custom_verifier_models.md）

## 原混噪录音复验

三套设置均在 PYNQ-Z2 上处理同一份 2,329.181 秒的原始录音。每套的 9,313 窗、111,756 个分类分数和触发时刻与软件复算一致。

| 设置 | 总命中 | 混噪命中 | 无目标段误触发 | 含目标词段额外触发 |
|---|---:|---:|---:|---:|
| 正式版 | 68 / 192 | 28 / 96 | 6 | 0 |
| 有界词尾修正 | **73 / 192** | **28 / 96** | **6** | **0** |
| 另一组冻结设置 | 74 / 192 | 28 / 96 | 9 | 0 |

有界词尾修正增加的 5 个命中来自未额外混噪的目标词。将原 WAV 上传一次，由板上 ARM 提取特征，两组的整段板上处理耗时为 99.61 和 165.42 秒。新设置每窗平均分类约 39,004 周期，较正式版增加约 190 周期。另一组冻结设置的无目标段误触发超出 6 次，保留其训练文件供对照。此前的旧会议版在原混噪录音实板结果为 87 / 192、32 / 96、29 次和 4 次。正式版计分（stock_mixed_board_scores.json） · 新设置计分（pooled_mixed_board_scores.json） · 另一组计分（strict_mixed_board_scores.json） · 三份板端逐窗输出（command_board_records.zip） · 旧会议版结果（../vehicle_speech_20261204/README.md#同一份混噪命令词录音）

## 复跑方法

在工程目录运行。把 `$recordings` 设为一份 WAV 的路径或按顺序排列的多个 WAV 路径。第二条命令选用本轮的命令词对照配置。默认的连续、短语音和四档图像入口沿用正式配置。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $recordings -SpeechEvents -OnDevice -VerifyDevice
$trial = '03_实验与结果/results/bench/crossroom_speech_20261204'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $recordings -SpeechEvents -OnDevice -VerifyDevice `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/speech_crossroom_30mhz -SpeechBundle "$trial/command_profile"
```

复算全部 AMI 与 ICSI 的逐词结果时，将 `$audio` 设为录音目录，`$amiAnnotations` 和 `$icsiAnnotations` 指向官方标注 ZIP。用 `-Capture ./meetings.txt` 运行多份会议录音，再将该路径传给下列命令。补充三场使用 `--additional-test`。

```powershell
python -B 02_验证与工具/tools/train_kws_crossroom.py score-board --annotations $amiAnnotations `
  --icsi-annotations $icsiAnnotations --audio $audio --capture ./meetings.txt --out ./words
```

训练时使用同一程序的 `fit`。用 `--command-train` 指定两份训练命令词目录，`--command-dev` 指定三份开发命令词目录，各目录含 `continuous.wav` 及对应标注。 `--older` 可指定旧词尾权重目录。第二次运行 `fit --margin-search --pool-meeting-errors`，从第一步已经导出的权重目录校准有界修正。可用普通构建入口的 `-KwsEventsBundle` 选择导出的命令词模型，`-PrepareOnly` 重新编译固件时，FPGA 配置文件取自已有的 `speech_suffix_30mhz`。
