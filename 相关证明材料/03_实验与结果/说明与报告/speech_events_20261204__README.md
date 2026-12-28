# 连续语音事件复放

同一批录音已复测按连续窗口训练的混噪改进版，实板命中 68 / 192，其中混噪命中 28 / 96。无目标词前段误触发 6 次，含目标词区段额外触发 0 次。混噪改进与逐词对比（../speech_noise_20261204/README.md）

PYNQ-Z2 在同一份常驻 FPGA 配置和语音程序上复放 **2,329.181 秒**的独立留出录音，识别到 **55 / 192** 个 `yes`。1,968.694 秒的无目标词前段误触发 **20 次**，相当于每小时 36.57 次。目标词出现后的区段没有额外触发。命中事件从估计发音起点到触发的中位数为 **402 ms**，第 95 百分位为 **968 ms**，以音频采样时间计算。全部 **9,313 窗、111,756 个分类分数**与电脑整数参考一致，两级请求编号均连续覆盖 1 至 9,313。实板结果（../resident_20261204/continuous_metrics.json） · 分数复核（../resident_20261204/continuous_checked.json） · 逐窗记录（../resident_20261204/continuous_board.txt）

此前 1,225 秒回放的板端记录依本页规则复算，仍为 36 / 64，1,033 秒无目标词前段误触发 5 次。两次回放所用的事件编排和背景不同。此前实板记录（../shared_inference_20261204/kws_continuous_board.txt）

| 留出测试 | 发布配置 | 验证时的短输入候选 |
|---|---:|---:|
| 命中 | 55 / 192 | 42 / 192 |
| 1,968.694 秒无目标词前段误触发 | 20 | 20 |
| 目标词出现后的额外触发 | 0 | 3 |
| 命中起点延迟中位数 / 第 95 百分位 | 402 / 968 ms | 551 / 1,010 ms |
| 命中相对估计发音结束的中位数 | 19 ms 后 | 89 ms 后 |
| 独立说一次 | 17 / 64 | 10 / 64 |
| 连说两次的第一声 | 11 / 64 | 12 / 64 |
| 连说两次的第二声 | 27 / 64 | 20 / 64 |

继续使用发布配置。取最近 1 秒的音频，每 250 ms 计算一次。验证集还比较了 125 ms 间隔、750 或 875 ms 输入、分差、相邻窗口平均以及再次触发所需的间隔。选择规则要求两类额外触发都无增加，符合该条件的配置中，发布配置命中最多。在无目标词前段的误触发持平时，短输入候选在验证集将命中从 58 提至 62，但目标词出现后的额外触发从 2 增至 3。留出测试中它漏词更多，且通常需要每秒计算 8 次。另以 125 ms 间隔查看整秒输入的单窗结果，192 个目标里有 131 个在可计分时段至少出现一次 `yes` 排第一，说明弱信号在部分漏词事件中仍然可见。验证配置与结果（trigger_profile.json）

在与发布配置完全相同的 250 ms 间隔和 1 秒输入下，192 个事件有 116 个至少一窗把 `yes` 排在首位，96 个至少一窗领先第二名 2 分，40 个至少一窗领先 5 分。保留原判断条件「连续两窗领先 2 分，或单窗领先 5 分」，只取消重复抑制，最多配对 64 个事件。实际命中 55 个，有 9 个事件被重复抑制挡住，另外 128 个从未满足发布触发条件。只取消重复抑制无法补回多数漏词。发布配置逐窗诊断（held_out_replay.json）

## 音频制作与计分

- 从 Speech Commands v0.02 完整数据的 `validation_list.txt` 与 `testing_list.txt` 分别读取录音。两份说话人名单无交集，每份回放的目标词来自 128 位说话人。验证和测试分别采用 1,000 条和 1,800 条无目标词的短录音，每份只抽取一次，前段实长分别为 1,088.558 和 1,968.694 秒。测试前段由 981.176 秒原录音和 987.518 秒混入环境声的录音组成，分别误触发 14 次和 6 次。两段录音的内容不同。
- 每份拼接音频含 64 个单独说一次的 `yes` 和 64 对同一人连说的 `yes`，每对使用同一人的两条不同录音。使用 20 ms 能量窗估计发音区间，两声间的插入间隔从 80、160、280、460 ms 中选择。半数目标保留原录音背景，半数额外混入均方根电平为 −36 dBFS 的环境声。验证使用数据集中的流水声，留出测试循环使用 ESC-50 中三条不同来源的吸尘器录音。合成音频模拟连说与混用环境声，吸尘器的原始录音各为 5 秒。Speech Commands v0.02（https://arxiv.org/abs/1804.03209） · ESC-50 录音目录（https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv）
- 每个触发至多命中一个事件，新回放从估计发音开始后 100 ms 至发音结束后 500 ms 内允许匹配。后一个词开始进入计分时，前一个词的计分截止。负样本时长扣除首秒缓冲，所有剩余触发计为目标词出现后区段的额外触发。为复算以前的录音，只有录音片段起始时刻的旧清单仍按片段起算。TensorFlow 连续语音识别（https://github.com/tensorflow/tensorflow/blob/master/tensorflow/examples/speech_commands/recognize_commands.py） · TensorFlow 连续回放评估（https://github.com/tensorflow/tensorflow/blob/master/tensorflow/examples/speech_commands/test_streaming_accuracy.py）

## 复跑

从工程包解压后的根目录执行下面的 PowerShell 命令。将 `$Speech` 指向已解压的 Speech Commands v0.02 完整数据目录，该目录下应有 `validation_list.txt`、`testing_list.txt` 和各词的录音目录。Python 需要 NumPy 和 SciPy。两份拼接 WAV 写入 `$Data` 下的工作目录，电脑复算结果保存在本目录。

```powershell
$Data = 'E:/codexproject/epv32_firmware_inference'
$Speech = "$Data/speech-train"
$Validation = "$Data/event_validation_20261204"
$Test = "$Data/event_test_20261204"
$Backgrounds = "$Data/event_backgrounds_20261204"
$Weights = '03_实验与结果/results/bench/kws/wuzhen_50487971_pool2'
$Results = '03_实验与结果/results/bench/speech_events_20261204'
$Noise = @('1-100210-A-36.wav', '2-106072-A-36.wav', '2-106073-A-36.wav')
New-Item -ItemType Directory -Force $Backgrounds | Out-Null
foreach ($Name in $Noise) {
    if (!(Test-Path -LiteralPath "$Backgrounds/$Name")) {
        Invoke-WebRequest "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/$Name" `
            -OutFile "$Backgrounds/$Name"
    }
}

python 02_验证与工具/tools/kws_stream_eval.py prepare --validation-root $Speech `
    --background "$Speech/_background_noise_/running_tap.wav" --out $Validation
python 02_验证与工具/tools/kws_stream_eval.py tune --bundle $Weights --wav "$Validation/continuous.wav" `
    --manifest "$Validation/continuous_manifest.json" --out "$Results/trigger_profile.json"
python 02_验证与工具/tools/kws_stream_eval.py prepare --test-root $Speech `
    --background "$Backgrounds/$($Noise[0])" "$Backgrounds/$($Noise[1])" "$Backgrounds/$($Noise[2])" --out $Test
python 02_验证与工具/tools/kws_stream_eval.py replay --bundle $Weights --wav "$Test/continuous.wav" `
    --manifest "$Test/continuous_manifest.json" --profile "$Results/trigger_profile.json" `
    --out "$Results/held_out_replay.json"
```

`replay` 使用与板端发布权重一致的整数模型，供比较候选规则。真实环境中持续采音的命中、误触发和端到端延迟仍缺少实测。独立复放明细（held_out_replay.json） · 麦克风入口（../../../../02_验证与工具/flow/pynq_z2/README.md#连续录音与麦克风）

## 在共享配置上复放

回放使用随工程包提供的常驻配置，每批提交至多 16 窗。板内中位数为 39,196 周期，时钟为 30.303 MHz。电脑从提交该批到收到对应窗结果的中位数为 23.187 ms，第 95 百分位为 39.828 ms，包含批内等待。下面的命令使用上节生成的 `$Test`、`$Weights`、`$Results`。实板执行摘要（../resident_20261204/continuous_run.txt）

```powershell
$Overlay = '03_实验与结果/results/pynq_z2/resident_30mhz'
$Capture = "$Test/resident_capture.txt"
& ./02_验证与工具/tools/run_shared_inference.ps1 -OverlayDirectory $Overlay -SpeechReplay "$Test/continuous.wav" `
    -TriggerConfig "$Results/trigger_profile.json" -Capture $Capture -SpeechBatchSize 16
python 02_验证与工具/tools/kws_stream_eval.py score --manifest "$Test/continuous_manifest.json" `
    --capture $Capture --out "$Test/resident_metrics.json"
python 02_验证与工具/tools/kws_stream_eval.py compare --bundle $Weights --wav "$Test/continuous.wav" `
    --captures $Capture --out "$Test/resident_compare.json"
```

随包的逐窗记录可以直接用 `score` 和 事件标注（../resident_20261204/continuous_manifest.json） 重新计分。复核 12 类分数时，`compare` 需要上节合成的连续 WAV。
