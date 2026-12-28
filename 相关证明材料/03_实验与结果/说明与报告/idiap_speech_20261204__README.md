# Idiap 远场短回应识别复验

第二次卷积重训在 Idiap 的独立远场录音中，把命中从 **1 / 49 提到 2 / 49**，误触发均为 **7 次**。TNO 的误触发增加 2 次，原混噪复放也未达到原指标。时序分支守住全部误触发和原混噪指标，三个房间均没有新增命中。正式入口采用原模型。

## 上一轮误触发归因

以相同录音、相同麦克风的触发时刻逐条对照。把相差不超过 500 ms、能够一一配对的误触发计为同一次。全卷积重训新增 43 次误触发，撤去 16 次，净增 27 次。将新增触发前分类分差最高的窗口与人工词位对齐，在该窗口内靠近词尾的位置选出候选词。43 次中有 19 次附近是 `yeah`，Idiap 的 14 次新增中有 8 次，另有 `idea`、`maybe` 等词。触发前存在叠音时，同时记录当时的话语和说话人数。按时刻配对的新增误触发（paired_false_words.csv） · 逐窗时间完全一致时的对照（new_false_words.csv）

上一轮 Idiap 的 11 个远场目标词中，有 2 个不超过 275 ms。只有 1 个在匹配区间内曾单独排到十二类第一，11 个的最高触发分均低于 56。另一路耳麦的 11 个目标中有 2 个曾排首位，也都未达到 56。上一轮 Idiap 的逐词最高分差（previous_idiap_missed_words.csv）

对 Idiap 的 8 次 `yeah` 邻近误触发做录音对照。把对应词位的混合音频暂时静音后，8 次的触发分全部低于 56，且降幅都大于静音等长前置片段时的降幅。这个对照定位了触发分依赖的音频时段。逐段静音与等长对照结果（idiap_yeah_occlusion.csv）

## 训练与独立录音

训练组使用 22 场会议的 667 个自然 `yes`，其中 156 个不超过 275 ms。Idiap 的训练会议提供 273 个目标词，其中 68 个短促词。主要增加了 `IS1000a`、`IS1000d`、`IS1008c` 的远场录音，同时补入 TNO 的两场会。用正式模型的高分非目标窗，以及上一轮声学模型的实际误触发窗及此前两窗补足训练难例。原有 `yeah`、`guess` 等近音标注之外，加入 `idea`、`yet`、`okay` 等易混词。对短促 `yes` 在词尾后 35、95、155、215、300 ms 取窗，使同一个词在整秒窗口里有不同位置。

训练补入 658 个上一轮声学模型误触发相关的难例窗，并新增 610 个短促词的偏移训练窗，其中 340 个来自 Idiap。训练比较固定点量化的卷积重训、用同词耳麦录音辅助远场声学训练，以及池化前的轻量时序分支。开发时优先控制原命令词复放的召回和两类误触发，再比较各房间的误触发、Idiap 阵列命中及短促词命中。正式触发打分和阈值固定。开发组用 7 场会议，另有 3 份命令词复放。独立验收的同一场录音和说话人均未用于这一轮的训练和开发。会议与麦克风安排（meeting_plan.json） · 说话人分组（recording_partition.csv） · 训练和评测程序（../../../../02_验证与工具/tools/train_kws_acoustic.py） · AMI 音频与人工标注（https://groups.inf.ed.ac.uk/ami/download/） · 远场训练参考（https://arxiv.org/abs/2006.02774）

独立实板验收统一使用 8 场完整会议的第一只桌面麦克风 `Array1-01`，共 32 名说话人、116 个匹配机会，其中 25 个短促词。Idiap 的场次为 `IS1009b`、`IS1005b`、`IS1004b`、`IS1001c`。爱丁堡为 `ES2004d`、`ES2010d`，TNO 为 `TS3011c`、`TS3006b`。

## 实板结果

| 房间 | 正式版命中 / 误触发 | 时序分支命中 / 误触发 | 第二次卷积重训命中 / 误触发 |
|---|---:|---:|---:|
| Idiap，49 个目标 | 1 / 7 | 1 / 7 | 2 / 7 |
| 爱丁堡，16 个目标 | 0 / 1 | 0 / 1 | 0 / 0 |
| TNO，51 个目标 | 0 / 4 | 0 / 4 | 0 / 6 |
| 合计，116 个目标 | 1 / 12 | 1 / 12 | 2 / 13 |

第二次卷积重训找回了 `IS1004b` 第 54.130 至 54.670 秒的 `yes`，触发在 54.750 秒。三版在同一批 25 个短促词上都只认出 1 个，来自 Idiap。会议复放从电脑批量送入已计算的特征，30.303 MHz 的 PYNQ-Z2 执行分类和触发。三个配置各跑 63,182 窗、758,184 个分类分数和相应触发时刻，板上输出与电脑逐窗复算一致。逐房间实板结果（meeting_board_by_room.csv） · 逐场结果（meeting_board_by_recording.csv） · 逐词触发时刻（meeting_board_by_word.csv）

原 2,329.181 秒混噪录音由 PYNQ-Z2 板上的 ARM 提取特征，自研 RISC-V 核完成分类与触发。三个配置各运行 9,313 窗、核对 111,756 个分类分数，每窗触发决定均与电脑复算一致。

| 实板配置 | 总命中 | 混噪命中 | 无目标段误触发 | 含目标词段额外触发 | 平均每窗分类周期 |
|---|---:|---:|---:|---:|---:|
| 正式版 | 68 / 192 | 28 / 96 | 6 | 0 | 38,814 |
| 轻量时序分支 | 68 / 192 | 28 / 96 | 6 | 0 | 42,654 |
| 第二次卷积重训 | 64 / 192 | 27 / 96 | 7 | 0 | 38,814 |

另外三套冻结模型在电脑定点复算中均未同时达到分房间和原录音的要求。用同词耳麦辅助的模型在 Idiap 认出 3 个，误触发为 18 次。五个新模型在独立录音上的短促词命中相同。工程包保留冻结权重与复现实板的方法。混噪实板结果（command_board_replay.csv） · 所有冻结模型电脑对照（frozen_model_comparison.csv） · 实板逐窗输出（board_records.zip）

## 复跑

连续 WAV 使用 `02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice`。运行多场会议时按上文顺序传入 WAV，并加 `-Capture ./meeting_windows.txt`。评测脚本接受 AMI、ICSI 官方人工标注 ZIP 及 WAV 目录，参数 `--meeting-plan` 传入此处的会议安排。

```powershell
$study = '03_实验与结果/results/bench/idiap_speech_20261204'
python -B 02_验证与工具/tools/train_kws_acoustic.py score-board --ami $ami --icsi $icsi --audio $audio --meeting-plan "$study/meeting_plan.json" --capture ./meeting_windows.txt --out ./words
```

卷积重训用 `fit --distant-short --command-focus --mine-with 03_实验与结果/results/bench/acoustic_speech_20261204/acoustic_model`。添加 `--paired-distill` 可利用对齐的耳麦录音。用上轮已有权重再次重训分类层时选择 `--head-only --start-from 03_实验与结果/results/bench/acoustic_speech_20261204/acoustic_model`。时序分支用 `local-fit --distant-short`。训练需要额外指定正式模型、特征缓存、两份训练用命令词和三份开发用命令词目录。

冻结权重位于 `frozen_models/`。以下命令用第二次卷积重训的权重编译并复跑。它将重编出的事件程序和正式 FPGA 配置放在同一目录。

```powershell
$model = "$study/frozen_models/seed_20261292"
$build = 'E:/codexproject/epv32_idiap_rebuild'
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -KwsEventsBundle $model -OutputDirectory $build
$fpga = '03_实验与结果/results/pynq_z2/resident_30mhz'
Copy-Item -LiteralPath @("$fpga/epv32_pynq.bit", "$fpga/epv32_pynq.hwh") -Destination "$build/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechEvents -OnDevice -VerifyDevice -SpeechBundle $model -OverlayDirectory "$build/shared"
```
