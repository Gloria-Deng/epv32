# 连续语音漏词改进

本页保留第一版连续窗口训练的结果。当前 `-SpeechEvents` 入口使用后续归一化模型。混噪改进与同批复验（../speech_noise_20261204/README.md）

在 PYNQ-Z2 上复跑同一批 2,329.181 秒的拼接录音，新版检出 **64 / 192** 个 `yes`。新版补回 32 个原先漏掉的词，同时漏掉 23 个原先能识别的词，净增 9 个。两版使用同一份 FPGA 配置、1 秒输入、250 ms 步长和同样的计分规则。新版 9,313 窗的 111,756 个分类分数与电脑整数参考逐项一致。逐词结果（events.csv） · 汇总（comparison.json） · 实板逐窗结果（board.txt） · 原版逐窗结果（../resident_20261204/continuous_board.txt）

| 指标 | 原常驻配置 | 连续语音新版 |
|---|---:|---:|
| 目标词命中 | 55 / 192（28.65%） | 64 / 192（33.33%） |
| 未额外混噪的目标词命中 | 28 / 96 | 48 / 96 |
| 混入环境声的目标词命中 | 27 / 96 | 16 / 96 |
| 连说的第一声命中 | 11 / 64 | 16 / 64 |
| 连说的第二声命中 | 27 / 64 | 28 / 64 |
| 1,968.694 秒无目标段误触发 | 20 | 12 |
| 无目标段每小时误触发 | 36.57 | 21.94 |
| 含目标词区段额外触发 | 0 | 0 |
| 起点至触发的中位数 | 402 ms | 422 ms |
| 起点至触发的第 95 百分位 | 968 ms | 886 ms |
| RISC-V 单窗推理周期 | 39,196 | 38,814 |

新版在未额外混噪的目标词上多检出 20 个，混入环境声的目标词少检出 11 个。无目标段的 12 次误触发均出现在未额外混噪的半段，原版两半分别为 14 次和 6 次。延迟按命中事件的音频时间统计，两版命中的词并不完全相同。单条语音沿用常驻程序，同一次实板连接复跑官方测试，3,668 / 4,890 条正确，58,680 个分类分数与原模型整数参考一致。

从新目录解压工程包后，分别在实板重跑原版和新版，逐窗核对每版 111,756 个分数并复现上述事件统计。重新训练所选初始化、再拟合触发器，得到与工程版完全相同的整数权重和触发设置。

## 改了什么

用 Speech Commands 训练侧录音制作 17,670 个原始窗口和 25,000 个连续窗口。连续窗口包含不同起点的目标词、连说、相邻其他词和训练背景声。保持网络结构、INT8 特征和每次训练的窗口数相同，分别以两次初始化比较原始切窗、连续切窗和困难负样本加权。沿用原触发规则时，第五轮的连续切窗在两次初始化均命中 81 / 192，高于对应原始切窗的 66 和 54，但误触发也更多。固定触发规则的训练对比（fixed_rule_validation.csv） · 训练录音清单（training_recordings.txt）

新触发器在电脑端用最近四窗的十二类整数分数和目标词分差做一次加权求和。权重从另一份训练侧拼接音频拟合，该音频有 768 个目标事件，背景与验证、最终回放不同。同一批验证说话人用两种编排回放，各有 192 个目标词。每份验证允许至多 9 次无目标段误触发及 1 次目标区段额外触发，优先选择两份中较低命中数最高的设置。所选设置两份均命中 67 个，无目标段误触发分别为 9、7 次，目标区段额外触发分别为 0、1 次。RISC-V 仍每步计算一次相同结构的十二分类网络。训练入口（../../../../02_验证与工具/tools/train_kws_events.py） · 触发器拟合（../../../../02_验证与工具/tools/train_kws_trigger.py） · 验证候选（validation_candidates.json）

另一组偏重检出的设置在同批实板回放命中 76 / 192，无目标段误触发 13 次，含目标词区段额外触发 2 次。工程入口选用表中的 64 次版本，两类误触发均未增加。偏重检出的实板结果（high_recall_comparison.json） · 逐窗结果（high_recall_board.txt）

## 从工程目录复跑

如需重建录音，按原版复放说明运行带 `--test-root` 的准备命令。以下命令重建本页所用权重的语音程序，再与原常驻版比较同一份 WAV。原版录音生成（../speech_events_20261204/README.md#复跑） · 本页整数权重和设置（../kws/continuous_events_20261204/）

```powershell
$Work = 'E:/codexproject/epv32_speech_events'
$Take = "$Work/test/continuous.wav"
$Old = '03_实验与结果/results/bench/resident_20261204'
$Bundle = '03_实验与结果/results/bench/kws/continuous_events_20261204'
$Build = "$Work/recall_rebuild"
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory $Build -KwsEventsBundle $Bundle
Copy-Item '03_实验与结果/results/pynq_z2/resident_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/resident_30mhz/epv32_pynq.hwh' -Destination "$Build/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $Take -SpeechEvents -SpeechBundle $Bundle `
  -OverlayDirectory "$Build/shared" -Capture "$Work/check_new.txt"
python -B 02_验证与工具/tools/select_kws_events.py compare --manifest "$Old/continuous_manifest.json" `
  --original "$Old/continuous_board.txt" --candidate "$Work/check_new.txt" `
  --events "$Work/check_events.csv" --output "$Work/check_comparison.json"
```

复跑原版时从相同目录执行以下命令。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $Take `
  -TriggerConfig '03_实验与结果/results/bench/speech_events_20261204/trigger_profile.json' `
  -Capture "$Work/check_old.txt"
```

### 重做训练与触发器拟合

用已解压的 Speech Commands v0.02 完整资料。训练另需 PyTorch 和 scikit-learn，实测版本分别为 2.14.0 CPU 与 1.9.0。下面重做已选中的初始化和第五轮。用 `--variant original` 或 `--variant hard` 可重做两个对照，将种子换为 20261204 并去掉 `--jitter` 可重做第一次初始化。

```powershell
$Source = 'E:/codexproject/epv32_firmware_inference/speech-train'
$SeedModel = '03_实验与结果/results/bench/kws/wuzhen_50487971_pool2'
$Noise = "$Source/_background_noise_"
$TrainNoise = @(Get-ChildItem $Noise -Filter '*.wav' | Where-Object Name -ne 'running_tap.wav' |
  Sort-Object Name | ForEach-Object FullName)

python -B 02_验证与工具/tools/train_kws_events.py prepare --speech-root $Source --published $SeedModel --out "$Work/data"
python -B 02_验证与工具/tools/train_kws_events.py train --data "$Work/data" --initialize "$SeedModel/model.pt" `
  --out "$Work/retrained" --variant aligned --epochs 7 --seed 20261205 --jitter 0.002
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --training-root $Source --out "$Work/training_replay" --background $TrainNoise
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Source --out "$Work/validation" --background "$Noise/running_tap.wav"
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Source --out "$Work/validation_other" `
  --background "$Noise/running_tap.wav" --seed 20261215
python -B 02_验证与工具/tools/train_kws_trigger.py --training-replay "$Work/training_replay" --validation-replay "$Work/validation" `
  --second-validation-replay "$Work/validation_other" --bundles "$Work/retrained/epoch05" --output "$Work/refit_choice.json"
```

## 待确认事项

- 计划中的不同设备和环境录制的自然连续语音，以及至少两小时的不同来源无目标音频尚待验证。当前数据覆盖同一批拼接录音，混噪目标命中下降，常驻配置继续作为普通入口的默认选项。
