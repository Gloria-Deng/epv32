# 短促 `yes` 的词尾定位与三房间复验

## 漏词定位

在此前九场会议的 20 个短词中，每个词在标注词尾附近都有旧版词尾分支能评分的位置。最强词尾响应在标注词尾允许范围内的有 11 个。12 类中独自排第一的只有 2 个，正式触发分最高为 38，20 个词都低于弱触发分 56。按人工标注有 14 个词与其他人的话重叠。逐词位置、分类分差和触发分（prior_short_words.csv） · 复算程序（inspect_short_words.py）

在词尾附近降低 3.2–7.5 kHz 的双频带能量 12 dB，13 个词的对齐响应下降。同一词中，把等长的前一段作相同处理，有 2 个响应下降。此对照依据人工词位，操作只作用在频带能量数组。原 15 ms 分支可利用词尾高频，但上一版权重的修正范围是 −10 至 0，遇到低分漏词不会提高 `yes` 分数。旧版权重与修正范围（../short_yes_20261204/frozen_models/frication_fast/suffix_model.json）

另比较训练和开发中的 86 个短词。同一说话事件的混合耳麦有 34 个曾把 `yes` 严格排在第一，桌上阵列为 22 个。51 个与他人发言重叠的短词分别为 17、10 个，其中只有 2、1 个达到一次弱触发分。两路均沿用正式模型和相同窗口。这些数字说明阵列收音和短词得分值得一起研究。同词双麦克风对照（paired_microphones.csv） · 双麦克风比较程序（compare_microphones.py）

## 两个训练起点与同划分对照

新分支取八个候选词尾位置，每处用连续两帧摩擦声，并量化同一位置之前的元音频带变化。每窗仍生成 32 字节，用两组四项整数点积，各组分别检查元音和摩擦声，较低分决定某位置的响应。15 ms 帧间隔不变，每窗频谱帧从 30 增至 38。原触发网络和阈值共用。另沿用 15 ms 词尾描述量在同一组会议上重训，用于比较特征设计和训练划分的影响。词尾特征（../../../../02_验证与工具/tools/kws_suffix.py） · 训练与整数权重导出（../../../../02_验证与工具/tools/train_kws_frication.py） · WeKws 开源实现（https://github.com/wenet-e2e/wekws） · 端点对齐研究（https://research.google/pubs/streaming-small-footprint-keyword-spotting-using-sequence-to-sequence-models/）

训练使用 19 场会议的 30 路录音，开发使用另外九场。试运行的两个起点采用相同训练划分和 8 轮更新。候选按开发录音选定后，才评分六场留出的阵列录音。留出会议覆盖 21 名说话人，与这次训练、开发使用的人不重叠。为留出两场 `IS1000`，与该组说话人有交集的 `IN1016`、`IS1000a`、`IS1000d` 未纳入本轮训练。同划分 15 ms 重训包括 1,841 个原步长正窗、971 个额外短词对齐正窗，以及 11,549 个易混词负窗。训练开发和独立录音划分（meeting_plan.json） · 会议与说话人列表（speakers_by_meeting.csv） · 三个冻结模型（frozen_models） · AMI 官方录音与标注（https://groups.inf.ed.ac.uk/ami/download/）

第二个训练起点和第一个在电脑上复算了同样的六场录音。新词尾位置的两个起点对 25 个短词均无净增益。相同划分的 15 ms 重训在电脑整数复算中额外触发一个 450 ms 的 `yes`，共减少 13 次误触发。按逐房间限制取开发入选方案进行实板比较。冻结模型电脑结果（fixed_computer_comparison.csv）


## PYNQ-Z2 实板结果

每格为「命中 / 误触发」。同六场阵列录音共 59,921 窗、4 小时 10 分钟。原混噪录音另有 9,313 窗。正式版、新词尾位置的开发入选起点、同划分 15 ms 重训各在板上执行 69,234 窗。每版的 830,808 个分类分数和全部触发决定都与电脑定点参考逐项核对。会议长录音的特征在电脑提取，分类与触发由 30.303 MHz 的 EPV32 完成。逐录音结果与周期（board_by_recording.csv） · 逐词触发（board_by_word.csv） · 比较程序（compare_board.py）

| 房间 | 真实词数 | 正式版 | 新词尾位置 | 15 ms 重训 | 15 ms 重训误触发次数/小时 |
|---|---:|---:|---:|---:|---:|
| Idiap | 62 | 0 / 7 | 0 / 7 | 1 / 4 | 5.71 → 3.27 |
| 爱丁堡 | 28 | 2 / 23 | 2 / 23 | 2 / 14 | 12.90 → 7.85 |
| TNO | 18 | 0 / 1 | 0 / 1 | 0 / 0 | 0.89 → 0.00 |
| 合计 | 108 | 2 / 31 | 2 / 31 | 3 / 18 | 7.50 → 4.35 |

15 ms 重训新增的一个 `yes` 来自 `IS1000c`，词长 450 ms。触发在词首后 470 ms、词尾后 20 ms。三个实板版本的短词均为 0 / 25，其中 Idiap 有 17 个。按 500 ms 容差配对无目标触发，重训移除 13 次，无新增，其中 3 次的邻近人工词位是 `yeah`。同窗可能还有其他人的声音。误触发时刻与邻近词（changed_false_triggers.csv）

| 同一份原混噪录音 | 全部命中 | 混噪命中 | 无目标段误触发 | 含目标词段额外触发 |
|---|---:|---:|---:|---:|---:|
| 正式版 | 68 / 192 | 28 / 96 | 6 | 0 |
| 新词尾位置 | 70 / 192 | 29 / 96 | 6 | 0 |
| 15 ms 重训 | 72 / 192 | 29 / 96 | 6 | 0 |

正式配置用时平均每窗 38,814 个分类周期。15 ms 重训为 39,241.48 个分类周期，增加约 427 周期、14.1 μs。重训的连续语音固件为 26,249 字节，比上一套 15 ms 词尾固件增加 44 字节。工程新增可选配置 `frication-15ms-retrained`，FPGA 沿用原词尾输入配置。正式入口继续选择 `official`。

## 音素定位数据

核查 AMI 官方自动音素数据，只使用本次训练和开发录音。按同词标注对齐，训练的 87 个短 `yes` 中有 56 个得到 `y eh s` 的三个时刻，另有 630 个短 `yeah` 对齐到 `y eh ax`、24 个短 `guess` 对齐到 `g eh s`。56 个短 `yes` 的 `/s/` 起点与人工词尾相差中位数 80 ms，四分位范围 60–110 ms。两套标注的个别词尾相差可达 360 ms。用这些时刻监督发音边界前，需要检查差距较大的样本。当前发布权重使用人工词位训练。对齐计数（official_phone_coverage.txt） · 检查程序（inspect_ami_phones.py） · AMI 自动词和音素说明（https://groups.inf.ed.ac.uk/ami/corpus/annotationpresent.shtml）

## 运行和复现

从源码或独立解压目录运行。`$wav` 指向任意连续 WAV。解压到项目目录以外时以 `-CredentialPath` 指定已有板卡登录文件。

```powershell
$wav = 'E:/codexproject/epv32_speech_events/test/continuous.wav'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechProfile frication-15ms-retrained -OnDevice -VerifyDevice
```

六份会议录音使用 AMI 发布的 `Array1-01.wav`，文件名和顺序分别为 `IS1000b`、`IS1000c`、`EN2001e`、`ES2007c`、`TS3003c`、`TS3011a`，第七份是原混噪录音。保存的逐窗文件从 `board_records.zip` 解压到 `$work`。六份会议 WAV 位于 `$work/audio`，混噪 WAV 和词位随原测试数据位于 `$mixed`。以下命令根据人工标注重新计分，同时核对已保存的电脑定点结果。AMI 官方下载（https://groups.inf.ed.ac.uk/ami/download/）

```powershell
$study = '03_实验与结果/results/bench/short_landmark_20261205'
python -B "$study/compare_board.py" --work $work --out $work --ami $ami --icsi $icsi --mixed $mixed
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -KwsEventsBundle "$study/frozen_models/same_split_frication" -OutputDirectory "$work/rebuilt"
```

## 独立解压复验

从独立解压目录一次提交图片、短 WAV、同一张图片和两份连续 WAV，得到 `deer`、`yes`、`deer`，重复图片的十类分数和 33,712 个周期相同。完整混噪录音由板上 ARM 提取特征，板内用时 160.393 秒，上传另用 18.454 秒。9,313 窗的分类分数、触发时刻、类别和 RISC-V 周期逐项等于电脑提取特征后的实板结果。第二份录音的 12 个分数、窗口时刻与触发也和电脑参考一致。解压实板读数（unpacked_board.txt） · 完整逐窗输出（board_records.zip）
