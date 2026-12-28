# 连续语音混噪改进

PYNQ-Z2 用同一批 2,329.181 秒录音复放 192 个 `yes`。本版命中 **68 / 192**，其中混入环境声的目标词命中 **28 / 96**。无目标段误触发 **6 次**，含目标词区段额外触发 **0 次**。每版使用同一份 FPGA 配置、1 秒输入和 250 ms 步长。新版实板 9,313 窗的 111,756 个分类分数均与电脑整数参考一致。对比第一版连续模型（comparison.json） · 对比原常驻版（comparison_original.json） · 逐窗结果（board.txt）

| 同批录音 | 原常驻版 | 第一版连续模型 | 混噪改进版 |
|---|---:|---:|---:|
| 目标词命中 | 55 / 192 | 64 / 192 | **68 / 192** |
| 混入环境声的目标词 | 27 / 96 | 16 / 96 | **28 / 96** |
| 未额外混噪的目标词 | 28 / 96 | 48 / 96 | 40 / 96 |
| 无目标段误触发 | 20 | 12 | **6** |
| 无目标段每小时误触发 | 36.57 | 21.94 | **10.97** |
| 含目标词区段额外触发 | 0 | 0 | **0** |
| 起点至触发的中位数 | 402 ms | 422 ms | **393 ms** |
| 起点至触发的第 95 百分位 | 968 ms | 886 ms | 879 ms |

相对第一版连续模型，本版补回 25 个词，漏掉 21 个原先命中的词，净增 4 个。混噪净增 12 个，未额外混噪净减 8 个。无目标段的 6 次误触发中，未额外混噪半段 5 次、混噪半段 1 次，第一版分别为 12 次和 0 次。每个命中与触发一一对应，延迟按命中词的音频时间计算。相对第一版的逐词结果（events.csv） · 相对原常驻版的逐词结果（events_original.csv）

工程包解压到新目录后，实板复跑得到相同的逐窗分数和触发结果。另从已生成的训练窗口重新训练模型并拟合触发器，所得整数权重和触发设置与工程内版本一致。

## 工程改动

每秒音频估计 16 个频带的背景能量，再按各自背景缩放能量。用增加了机械声和雨声的训练录音重新训练原十二分类网络，三窗整数分数在电脑端通过 16 个隐藏单元判定是否触发。FPGA 上的输入大小仍为 512 字节，每窗推理 38,814 周期。单条语音沿用常驻模型，本次实板重跑官方测试仍为 3,668 / 4,890，逐项核对了 58,680 个分数。归一化代码（../../../../02_验证与工具/tools/kws_data.py） · 触发器（../../../../02_验证与工具/flow/pynq_z2/kws_stream.py） · PCEN 论文（https://arxiv.org/abs/1607.05666）

在两份流水声开发编排和一份不同来源的吸尘器声开发编排中比较候选。三份开发录音都用官方验证说话人，验收录音沿用官方测试说话人。选中的设置在三份开发回放分别命中 65、73、56 个，混噪分别命中 30、40、22 个。无目标段误触发分别为 3、4、4 次，含目标词区段额外触发均为 0。较激进的设置在同批验收录音的软件复算命中 87 个、其中混噪 36 个，无目标段与含目标词区段却分别有 15 次和 1 次误触发。工程入口使用实板通过两类误触发要求的设置。开发候选（validation_selection.json） · 吸尘器开发编排（validation_vacuum_manifest.json） · 偏重检出的软件复算（high_recall_software.json）

## 复跑

从工程目录运行。若没有本机生成的 WAV，按原版的 `--test-root` 命令重建同一批录音。默认的 `-SpeechEvents` 使用本页模型，单条语音及图像继续走常驻程序。录音制作（../speech_events_20261204/README.md#复跑） · 整数权重和触发设置（../kws/continuous_noise_20261204/）

```powershell
$Take = 'E:/codexproject/epv32_speech_events/test/continuous.wav'
$Out = 'E:/codexproject/epv32_speech_noise'
$First = '03_实验与结果/results/bench/speech_recall_20261204'
$Resident = '03_实验与结果/results/bench/resident_20261204'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $Take -SpeechEvents -Capture "$Out/check_board.txt"
python -B 02_验证与工具/tools/select_kws_events.py compare --manifest "$Resident/continuous_manifest.json" `
  --original "$First/board.txt" --candidate "$Out/check_board.txt" `
  --events "$Out/check_events.csv" --output "$Out/check_comparison.json"
```

### 重做训练

从 ESC-50 下载下列录音到两个目录。训练背景与吸尘器开发背景按原始录音来源区分，验收用的三条吸尘器录音维持上一轮的选取。训练使用 Speech Commands v0.02 官方训练侧。Python 除项目原依赖外需要 PyTorch 和 scikit-learn。本次模型训练使用 PyTorch 2.14.0 CPU，触发器训练使用 scikit-learn 1.9.0。ESC-50 录音目录（https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv） · Speech Commands（https://arxiv.org/abs/1804.03209）

```powershell
$Out = 'E:/codexproject/epv32_speech_noise'
$Source = 'E:/codexproject/epv32_firmware_inference/speech-train'
$Base = '03_实验与结果/results/bench/kws/wuzhen_50487971_pool2'
$Esc = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio'
$Files = @{
  train_noise = @('3-135469-A-35.wav','3-151269-A-35.wav','3-151273-A-35.wav',
    '3-115382-A-44.wav','3-119455-A-44.wav','3-128160-A-44.wav',
    '3-132852-A-10.wav','3-140774-A-10.wav','3-142005-A-10.wav',
    '3-150979-A-40.wav','3-150979-B-40.wav','3-150979-C-40.wav')
  dev_noise = @('3-152020-A-36.wav','4-146200-A-36.wav','5-182007-A-36.wav')
}
foreach ($Group in $Files.Keys) {
    New-Item -ItemType Directory -Force "$Out/$Group" | Out-Null
    foreach ($Name in $Files[$Group]) {
        if (!(Test-Path -LiteralPath "$Out/$Group/$Name")) {
            Invoke-WebRequest "$Esc/$Name" -OutFile "$Out/$Group/$Name"
        }
    }
}
$TrainNoise = @(Get-ChildItem "$Out/train_noise" -Filter '*.wav' | Sort-Object Name | ForEach-Object FullName)
$DevNoise = @(Get-ChildItem "$Out/dev_noise" -Filter '*.wav' | Sort-Object Name | ForEach-Object FullName)
$Tap = "$Source/_background_noise_/running_tap.wav"
python -B 02_验证与工具/tools/train_kws_events.py prepare --speech-root $Source --published $Base `
  --out "$Out/bands_windows" --noise-background $TrainNoise --noise-reduction
python -B 02_验证与工具/tools/train_kws_events.py train --data "$Out/bands_windows" --initialize "$Base/model.pt" `
  --out "$Out/bands" --variant aligned --epochs 10 --threads 4 --seed 20261206
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --training-root $Source --out "$Out/training_replay" `
  --background $TrainNoise --seed 20261210
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Source --out "$Out/validation_tap" --background $Tap
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Source --out "$Out/validation_tap_other" `
  --background $Tap --seed 20261215
python -B 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Source --out "$Out/validation_vacuum" `
  --background $DevNoise --seed 20261218
python -B 02_验证与工具/tools/train_kws_trigger.py --training-replay "$Out/training_replay" `
  --validation-replay "$Out/validation_tap" --second-validation-replay "$Out/validation_tap_other" `
  --extra-validation-replay "$Out/validation_vacuum" --noise-reduction --nonlinear --seed 20261212 `
  --validation-negative-budget 7 --validation-extra-budget 0 --validation-mixed-goal 32 --validation-total-goal 67 `
  --bundles "$Out/bands/epoch07" "$Out/bands/epoch08" "$Out/bands/epoch09" --output "$Out/refit.json"
```

需要独立重编固件时，从工程目录运行 `02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly`。这会用工程内的量化权重重建 `shared/kws_events.bin`。

## 待确认事项

- 后续已在 OpenSLR 的独立英语朗读上完成复验，涵盖 40 名朗读者、949 条无目标录音，实际取窗覆盖 7,430.750 秒。不同设备和房间中的自然会话仍待采集。设备端实测与逐词结果（../edge_speech_20261204/README.md）
