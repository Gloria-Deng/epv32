# 远场短词的四麦克风对照

从 AMI 桌面阵列取第 1、3、5、7 路同步录音。四路均为 16 kHz，沿半径 10 cm 的圆周每 90° 取一个位置。按传播时差对齐同一方向的声音，叠加四路，并比较四个方向。另比较方向内增益和不固定方向的混合。录音输出保持原长度和时间坐标。AMI 下载（https://groups.inf.ed.ac.uk/ami/download/） · 阵列布置（https://publications.idiap.ch/downloads/papers/2015/Himawan_INTERSPEECH_2015.pdf#page=3） · 多麦克风关键词检测研究（https://research.google/pubs/supervised-noise-reduction-for-multichannel-keyword-spotting/）

## 独立会议实板结果

六场会议覆盖 24 名说话人，人工标出 128 个 `yes` 和其中 27 个不超过 275 ms 的短词。与单麦克风相比，固定四路阵列处理少命中 2 个词。两种方式都只命中 TNO 的同一个 270 ms 短词，阵列处理后的触发比单麦克风晚 250 ms。Idiap 误触发从 1 次升至 5 次，阵列方案作为实验保留。

| 地点 | 命中，单麦克风→四路 | 短词命中，单麦克风→四路 | 误触发次数，单麦克风→四路 | 每小时误触发，单麦克风→四路 |
|---|---:|---:|---:|---:|
| Idiap | 0→0 / 8 | 0→0 / 4 | 1→5 | 1.14→5.68 |
| 爱丁堡 | 2→0 / 46 | 0→0 / 5 | 11→7 | 5.77→3.67 |
| TNO | 2→2 / 74 | 1→1 / 18 | 4→3 | 3.64→2.73 |
| 合计 | 4→2 / 128 | 1→1 / 27 | 16→15 | 4.12→3.86 |

测试集有 19 个短词与他人发言重叠。单麦克风和固定方向阵列分别有 9、6 个短词至少在一个窗口将 `yes` 排第一。Idiap 新出现这种窗口的短词有 1 个，实板依旧没有触发这个词。两个输入各运行 56,374 窗，每窗固定 38,814 个 RISC-V 周期，合计 1,352,976 个分类分数及全部触发时刻与电脑整数参考逐项一致。逐场周期（board/meetings.csv） · 逐词结果（board/words.csv） · 实板原始输出（board/board_replays.zip）

同板重放原混噪录音，正式单声道设置命中 68 / 192，混噪部分 28 / 96，两类误触发分别为 6 次和 0 次。这份录音使用原单声道输入。原混噪对照（board/mixed_result.json）

## 开发录音

四场会议有 17 名说话人，人工标出 79 个 `yes`，其中 21 个不超过 275 ms。排除与下一个 `yes` 共用的窗口后，单麦克风有 4 个短词出现过 `yes` 排第一的窗口。在四路阵列生成的各个版本中逐个词取最高值，有 12 个短词出现过这一现象。九种阵列处理用同一语音权重和 250 ms 步长，分别处理完整录音。各方向能触发的短词合起来仍只有原来同一个。

将四路按相对于第 1 路麦克风的方向固定对齐，选出 `steer_0`。在开发集上，Idiap 从 1 / 59 到 3 / 59，爱丁堡从 2 / 6 到 1 / 6，TNO 为 0 / 14。误触发分别从 10、16、2 次降到 6、13、0 次。短词仍为 1 / 21。按先比较是否有房间增加误触发、再比较短词与全部命中的顺序确定设置。后来用于实板比较的六场会议、24 名说话人与这四场完全分开。九种处理与单麦克风逐场对照（development/meetings.csv） · 逐词分数（development/words.csv） · 设置（selection.csv） · 会议划分（meeting_groups.json）

## 处理和复验

每次变换使用 512 点、16 ms 步进。四路片段按批读入，经平方根 Hann 窗、相位平移、重叠相加生成单声道，单个批次最多 320 帧。流式读入与整段读入在 `IS1000b` 的约 39 分钟录音上产生完全相同的 75,000,536 字节 WAV。电脑只离线生成这一路 WAV。正常回放入口沿用正式单声道录音权重和触发设置，RISC-V 运行整数分类。语音训练来源及混噪复测（../speech_noise_20261204/README.md）

以下命令从源码根目录执行。将 `$ami` 指向 AMI 人工标注压缩包，将 `$original` 指向原混噪录音及词位清单所在目录。

```powershell
$study = '03_实验与结果/results/bench/array_speech_20261205'
$work = 'E:/codexproject/epv32_array_speech_20261205'
$bundle = '03_实验与结果/results/bench/kws/continuous_noise_20261204'
python -B "$study/download_ami_array.py" --groups "$study/meeting_groups.json" --split test --out "$work/signals"
python -B "$study/array_frontend.py" --groups "$study/meeting_groups.json" --paths "$work/signals/test_paths.json" --split test --views steer_0 --out "$work/rendered"
python -B "$study/evaluate_array.py" --ami $ami --groups "$study/meeting_groups.json" --paths "$work/signals/test_paths.json" --rendered "$work/rendered" --bundle $bundle --cache "$work/scores" --out "$work/test_computer" --split test --modes mono steer_0
$meetings = (Get-Content "$study/meeting_groups.json" -Raw | ConvertFrom-Json).test
$index = 0
foreach ($meeting in $meetings) {
    $index += 1
    & ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechProfile official -SpeechBatchSize 128 -SpeechReplay "$work/signals/$meeting.Array1-01.wav" -Capture "$work/mono_board_$index.txt"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechProfile official -SpeechBatchSize 128 -SpeechReplay "$work/rendered/$meeting.steer_0.wav" -Capture "$work/steer_0_board_$index.txt"
}
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechProfile official -SpeechBatchSize 128 -SpeechReplay "$original/continuous.wav" -Capture "$work/mixed_board.txt"
python -B "$study/compare_array_board.py" --ami $ami --groups "$study/meeting_groups.json" --bundle $bundle --cache "$work/scores" --captures $work --mixed "$original/continuous_manifest.json" --mode steer_0 --out "$study/board"
```
