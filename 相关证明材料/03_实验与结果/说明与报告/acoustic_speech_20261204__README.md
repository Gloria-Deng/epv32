# 自然会话声学重训与独立实板复验

全卷积重训在独立会议中从 **4 / 71 提到 5 / 71**。伯克利两场会议各多认出 1 个，爱丁堡少认出 1 个，Idiap 两版均未命中。会议误触发从 71 次增到 98 次，正式入口继续使用原模型，声学重训固件作为可选版本提供。

## 训练与独立录音

用 AMI、ICSI 的人工词位构建训练样本。17 场训练会议共 72 名说话人、498 个 `yes`，其中 102 个不超过 275 ms，308 个与同一人相邻的词间隔不超过 120 ms。难例包含 4,633 个 `yeah`、164 个 `yep`、124 个 `guess`，连同 `less`、`press` 等共 5,079 个词位。训练时增加短促回应和连读窗的权重，避免把正例附近的窗口当成负例，并重复训练正式版容易误报的近音窗。会议的 33,795 个入选窗口中有 1,541 个正例窗和 13,357 个近音词负例窗。两份训练用命令词长录音提供分数约束。

选模型用 7 场 AMI 开发会议和另外 3 份命令词录音。训练、开发和本轮会议验收的说话人按人划开，同一场的两种麦克风始终归在一组。验收用 6 场完整会议、28 名说话人、47 个独立真实词。AMI 的四场会议各用混合耳麦和一条桌面阵列，ICSI 的两场会议各用官方交互录音，同一 AMI 词按麦克风分别计分，得到 71 次匹配机会。全部 10 份录音均未参与训练和模型选择。录音与说话人分组（recording_partition.csv） · AMI 录音与人工标注（https://groups.inf.ed.ac.uk/ami/download/） · ICSI 录音与人工标注（https://groups.inf.ed.ac.uk/ami/icsi/download/）

- 爱丁堡 `ES2002d`、`ES2009a`。
- Idiap `IS1001a`、`IS1004c`。
- 伯克利 ICSI `Bro017`、`Bed011`。

## 声学模型

全卷积重训使用与正式版相同的输入频带和整数换算比例，更新深度可分离卷积及十二类分类权重。命令词样本同时约束每窗分类分数以及原触发网络计算的分数，减少对原混噪命令词的影响。模型导出后，打分网络、步长、阈值、连续确认及抑制时间与正式版一致。

开发阶段另比较只重训分类层、重点重训第二段卷积及分类层、两种加入高频信息的输入，以及池化前的轻量发音分支。发音分支从第二段卷积读取相邻三帧，用 8 个整数滤波器分别对早段和晚段做最大池化。它复用芯片的 `VMAC4S`，开发选中的权重在独立录音上未增加命中。各路线先用开发组锁定模型再跑独立录音。各路线冻结模型的电脑定点比较（fixed_model_comparison.csv） · 全卷积重训的开发对照（original_fit_development.json） · 发音分支的开发对照（phonetic_fit_development.json） · 训练程序（../../../../02_验证与工具/tools/train_kws_acoustic.py）

## 会议和混噪实板结果

| 房间 | 应匹配 | 正式版命中 | 重训版命中 | 净变化 | 正式版误触发 | 重训版误触发 |
|---|---:|---:|---:|---:|---:|---:|
| 爱丁堡 | 26 | 2 | 1 | −1 | 9 | 18 |
| Idiap | 22 | 0 | 0 | 0 | 28 | 35 |
| 伯克利 ICSI | 23 | 2 | 4 | +2 | 34 | 45 |
| 合计 | 71 | 4 | 5 | +1 | 71 | 98 |

新增命中来自 `Bro017` 和 `Bed011`，分别是 380 和 500 ms 的连读词。退步是 `ES2002d` 的桌面阵列录音。这组新增命中未覆盖不超过 275 ms 的短促词。会议复放由电脑批量送入特征，30.303 MHz 的 PYNQ-Z2 执行分类与触发。两版各处理 84,194 个窗口，1,010,328 个分类分数和逐窗触发决定均与电脑定点复算一致。两版每窗分类均为 38,814 周期，约 1.281 ms。合计约 5.83 小时的无目标时段，误触发从每小时 12.175 次增至 16.805 次。按房间及每小时结果（meeting_board_by_room.csv） · 逐录音实板结果（meeting_board_by_recording.csv） · 逐词触发时刻（meeting_board_by_word.csv）

原混噪录音长 2,329.181 秒。三套配置均从同一份 WAV 出发，板上 ARM 提取特征，RISC-V 核分类并判断触发。每套的 9,313 个窗口、111,756 个分类分数和所有触发决定均与电脑复算一致。

| 配置 | 总命中 | 混噪命中 | 无目标段误触发 | 含目标词段额外触发 | 板上整段处理 |
|---|---:|---:|---:|---:|---:|
| 正式版 | 68 / 192 | 28 / 96 | 6 | 0 | 99.506 秒 |
| 全卷积重训 | **69 / 192** | **30 / 96** | **6** | **0** | 100.179 秒 |
| 只重训分类层 | 69 / 192 | 28 / 96 | 6 | 1 | 100.411 秒 |

全卷积重训在保持两类误触发次数的情况下，混噪词净增 2 个，其余目标净少 1 个。十二类分类的每窗周期相同。事件固件从 25,789 字节增到 25,810 字节，其余九份板用文件逐字节一致，包括 FPGA 配置、四档图像与普通语音使用的程序。混噪命中和耗时（command_board_replay.csv） · 正式版逐组计分（reference_command_scores.json） · 全卷积重训逐组计分（original_fit_command_scores.json） · 实板逐窗结果（board_records.zip）

## 运行与复现

在项目目录中将 `$recordings` 设为自己的连续 WAV 或多份 WAV 的路径。第一条使用默认模型，第二条选择本轮声学重训。`-OnDevice -VerifyDevice` 在板上完成完整 WAV 处理，由电脑逐窗复算分类分数及触发决定。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $recordings -SpeechEvents -OnDevice -VerifyDevice
$result = '03_实验与结果/results/bench/acoustic_speech_20261204'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $recordings -SpeechEvents -OnDevice -VerifyDevice -OverlayDirectory 03_实验与结果/results/pynq_z2/speech_acoustic_30mhz -SpeechBundle "$result/acoustic_model"
```

要复算会议逐词结果，按上面的会议顺序传入 WAV，每场 AMI 先耳麦、再桌面阵列，最后传入两份 ICSI。运行时加 `-Capture ./meetings.txt`。`$ami` 和 `$icsi` 指向官方人工标注 ZIP，`$audio` 指向录音目录。AMI 文件用 `会议名.Mix-Headset.wav` 或 `会议名.Array1-01.wav`，ICSI 官方 `会议名.interaction.wav` 在此目录用 `会议名.Mix-Headset.wav`。

```powershell
python -B 02_验证与工具/tools/train_kws_acoustic.py score-board --ami $ami --icsi $icsi --audio $audio --capture ./meetings.txt --out ./words
```

重训时用 `fit`，提供同样的标注和录音目录、正式模型目录 `--bundle 03_实验与结果/results/bench/kws/continuous_noise_20261204`、`--cache` 和 `--out`，以及含 `continuous.wav` 与对应标注的 `--command-train` 和 `--command-dev` 目录列表。全卷积版本使用 `--layout original --epochs 5`。`prepare` 可先生成各频带输入，`evaluate` 用于固定模型后的独立录音复算，`--candidates` 接受 `acoustic_model` 和 `comparison_models` 中的权重目录。固件可从正常入口用 `02_验证与工具/tools/build_shared_inference.ps1 -KwsEventsBundle "$result/acoustic_model"` 重建。
