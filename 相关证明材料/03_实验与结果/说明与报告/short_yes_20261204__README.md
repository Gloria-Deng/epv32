# 短促 yes 的取窗与池化前词尾判断

新留出的 9 场远场录音里，正式版与两个实板词尾版本的短促词命中均为 **0 / 20**。15 ms 双滤波器分支把会议误触发从 **19 次降到 14 次**，每个房间的误触发都未增加。原混噪录音保持 **68 / 192**、混噪 **28 / 96**，两类误触发为 **6 次和 0 次**。该分支作为可选配置提供。

## 250 ms 步长逐词复算

复查上一轮八场会议的 25 个短促 `yes`，词长不超过 275 ms。按照词位逐个对照原 250 ms 窗口和每 31.25 ms 一处的窗口终点。每次打分仍取相隔 250 ms 的历史分类分，沿用原强触发和弱触发确认条件。原定步长的 67 个匹配窗口全部对照了上一轮实板分类分。

| 房间 | 短词 | 原步长曾将 yes 排第一 | 加密复算曾将 yes 排第一 | 达到原触发条件 |
|---|---:|---:|---:|---:|
| Idiap | 6 | 2 | 5 | 1 → 1 |
| 爱丁堡 | 3 | 1 | 2 | 0 → 0 |
| TNO | 16 | 4 | 11 | 0 → 0 |
| 合计 | 25 | 7 | 18 | 1 → 1 |

加密后多出 11 个至少一窗将 `yes` 独自排在首位的词。一个漏词达到弱触发分，仍未满足连续确认。原步长实板唯一命中的短词也是加密复算中唯一达到原触发条件的词。本轮固件仍用 250 ms 步长。25 个短词的逐词窗口与分数（short_word_phases.csv） · 步长复算程序（../../../../02_验证与工具/tools/kws_short_phase.py）

## 池化前的词尾摩擦声

分支在每个候选时刻检查两段信号能否一起成立。一个整数滤波器看 3.2–5.3 kHz 与 5.3–7.5 kHz 高频摩擦的持续性和频带分布，另一个看前段元音后是否出现高频上升和元音衰减。同一时刻先取两种支持的较小值，再跨时刻做最大池化。这样，相邻词里的单次高频尖峰和孤立的元音减弱所得到的支持较小。

每个窗口补充 32 字节词尾特征，复用已验证的 FPGA 输入接口。双滤波器对八个时刻执行四条 `VMAC4S`。板上在主网络平均池化前计算这个分支，将结果用于分类后的 `yes` 分数修正。比较了单滤波器、双滤波器以及帧间隔从 30 ms 缩短到 15 ms 的双滤波器，主网络权重、打分历史、确认和触发阈值相同。

用 22 场训练会议的 667 个自然 `yes`，其中 156 个是短促词。将正例的学习范围约束在词尾附近，并加入 `yeah` 及 `guess`、`less`、`test` 等易混词。开发用 9 场会议和三份命令词录音。词位用于训练时序，训练资料只给出单词边界。训练程序（../../../../02_验证与工具/tools/train_kws_frication.py） · 会议划分（meeting_plan.json） · AMI 人工标注和音频（https://groups.inf.ed.ac.uk/ami/download/） · 擦音频谱随时间的变化（https://pmc.ncbi.nlm.nih.gov/articles/PMC5132428/）

## 新录音实板

新留出的 9 场会议全部用第一只桌面麦克风 `Array1-01`，共 28 名说话人、105 个真实词、20 个短促词。新录音及其说话人均未用于本轮训练和选参，开发结束后冻结分支权重和修正范围。Idiap 为 `IS1009a`、`IS1009c`、`IS1005c`、`IS1001b` 和 `IS1001d`，爱丁堡为 `ES2008b` 和 `ES2011c`，TNO 为 `TS3011d` 和 `TS3007c`。

每格是「命中 / 误触发」。正式版与两套双滤波器程序各在 PYNQ-Z2 上处理 64,142 窗，共核对每套 769,704 个分类分数及全部触发决定。九场会议由电脑提取特征，板上 RISC-V 核完成分类和触发。

| 房间 | 目标词 | 正式版 | 15 ms 词尾 | 30 ms 词尾 |
|---|---:|---:|---:|---:|
| Idiap | 46 | 0 / 10 | 0 / 10 | 0 / 10 |
| 爱丁堡 | 9 | 0 / 5 | 0 / 2 | 0 / 5 |
| TNO | 50 | 1 / 4 | 1 / 2 | 1 / 4 |
| 合计 | 105 | 1 / 19 | 1 / 14 | 1 / 19 |

按无目标时段统计，15 ms 分支的误触发从每小时 4.290 次降到 3.161 次。以 500 ms 容差配对触发时刻，5 次取消的误触发中有 3 次的最近人工词位为 `yeah`。15 ms 配置降低缺少词尾支持的 `yes` 分数。30 ms 分支允许提高有词尾支持的候选分数，会议命中持平，在混噪命令词录音合计多认出 1 个。逐房间实板计分（meeting_board_by_room.csv） · 逐场结果（meeting_board_by_recording.csv） · 逐词触发时刻（meeting_board_by_word.csv） · 取消的误触发及对应词位（changed_false_triggers.csv） · 冻结模型电脑对照（frozen_model_comparison.csv）

同一份原混噪 WAV 长 2,329.181 秒。每种配置在板上处理 9,313 窗，分类分数和触发决定均与电脑定点复算一致。

| 配置 | 总命中 | 混噪命中 | 无目标段误触发 | 含目标词段额外触发 | 会议每窗分类周期 |
|---|---:|---:|---:|---:|---:|
| 正式版 | 68 / 192 | 28 / 96 | 6 | 0 | 38,814 |
| 15 ms 词尾 | 68 / 192 | 28 / 96 | 6 | 0 | 39,238 |
| 30 ms 词尾 | 69 / 192 | 28 / 96 | 6 | 0 | 39,242 |

15 ms 分支的事件固件为 26,205 字节，较正式版增加 416 字节。15 ms 分支复用工程已有的词尾输入配置。原混噪 WAV 直接由板上 ARM 提取特征时，正式版耗时 100.471 秒，15 ms 分支耗时 186.382 秒。15 ms 分支的 ARM 路径与电脑提取特征时的 9,313 窗分类分数和触发决定逐项一致。已复验原有词尾版本的正常 WAV 入口。原录音实板计分（command_board_replay.csv） · 实板逐窗记录（board_records.zip）

## 使用与复现

正式连续语音从 `02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice` 运行。复算九场会议时，按上文顺序指定录音，用 `-Capture ./meetings.txt` 保存每窗结果。`--meeting-plan` 含麦克风安排，`$ami` 和 `$icsi` 分别指向两套人工标注 ZIP，`$audio` 指向 WAV 文件夹。

```powershell
$study = '03_实验与结果/results/bench/short_yes_20261204'
python -B 02_验证与工具/tools/train_kws_acoustic.py score-board --ami $ami --icsi $icsi --audio $audio --meeting-plan "$study/meeting_plan.json" --capture ./meetings.txt --out ./words
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice -OverlayDirectory 03_实验与结果/results/pynq_z2/speech_frication_30mhz -SpeechBundle "$study/frozen_models/frication_fast"
```

重训入口为 `02_验证与工具/tools/train_kws_frication.py fit`，使用相同会议分组、正式模型和特征缓存。双滤波器用 `--banks 2`，15 ms 版本加 `--layout frication_fast`。`evaluate` 用于固定候选后的独立复算。冻结模型放在 `frozen_models/`。
