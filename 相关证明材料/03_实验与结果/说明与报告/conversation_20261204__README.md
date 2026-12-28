# AMI 自然会话上的关键词对照

用 AMI 非脚本会议的耳麦混音和单路桌面阵列作同场对照。训练用 IN1008、EN2006a，开发用 EN2009b、IN1001，验收用 EN2001b、EN2004a、EN2002a。用官方人员编号核实三组没有共同说话人。每个验收通道评分覆盖约 2.497 小时无目标时段，两路来自同一组 53 个标注词。标注取 AMI 官方发布的单词时间，只计转写为 `yes` 的词。录音、设备和逐词位置（recordings.json） · AMI 音频及标注（https://groups.inf.ed.ac.uk/ami/download/） · AMI 转写说明（https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml）

| 验收配置 | 耳麦命中 / 53 | 耳麦误触发 | 阵列命中 / 53 | 阵列误触发 |
|---|---:|---:|---:|---:|
| 原常驻语音 | 7 | 99 | 2 | 39 |
| 现用连续语音 | 3 | 29 | 2 | 20 |
| 沿用现有权重，只重选触发条件 | 2 | 17 | 2 | 13 |
| 原频带加入真实会话训练 | 1 | 19 | 1 | 12 |
| 标准 20–4,000 Hz Mel 加入真实会话训练 | 1 | 13 | 2 | 6 |

开发集上的现用版耳麦、阵列误触发分别为 23、25 次。触发条件候选以这两个数字为同通道上限，两窗连续确认和三窗内两窗达标均命中 5 个，前者误触发更少。两路各限制为 18 次及以下时，两种确认方式都没有符合的设置。开发集误触发上限对照（trigger_budget_curve.csv）

重训候选还把朗读实绩 11.63 次每小时用作各通道的开发上限。权重和触发设置从开发集固定后才跑表中的三场验收会话。原频带和标准 Mel 的候选在独立会话均减少了误触发，命中也随之减少。发布的连续语音配置继续沿用现用版本。触发比较（trigger_only_choice.json） · 原频带开发选择（conversation_choice.json） · 标准 Mel 开发选择（standard_choice.json）

原频带沿用实际非零频点 62.5–2,125 Hz。标准 Mel 先等间隔取 Mel 刻度，再把三角滤波器边界换算回 Hz，对准 FFT 的 Hz 轴，32×16 的量化输入和推理结构沿用。原频带与标准 Mel 使用相同的 Speech Commands 训练划分和训练会议，训练会议提供实际连说的正例及无目标、近似词和背景反应窗口。标准 Mel 重新训练并导出自己的 INT8 权重。验收输入取原始连续音频。匹配从词起点后 100 ms 到词尾后 500 ms，遇后一目标在其开始计分前截止。每次触发至多计一个目标，落在其余位置的触发计作误触发。训练和计分入口（../../../../02_验证与工具/tools/kws_conversation.py）

## 设备端核对

同一段 30 秒阵列音频分别实板运行现用版和标准 Mel 候选，每版都只上传一次 WAV。每版 117 窗、1,404 个分类分数和全部触发结果与各自电脑整数参考一致。ARM 每窗平均用时由约 10.11 ms 变为约 10.77 ms；RISC-V 分类同为 38,814 周期。另用包含命中的真实会话片段验证标准 Mel，在 37 窗中实际触发一次，444 个分类分数和触发逐窗对应。现用逐窗结果（meeting_old_board.txt） · 标准 Mel 逐窗结果（meeting_standard_board.txt） · 标准 Mel 单次命中核对（meeting_standard_positive_board.txt）

## 重建入口

AMI 手工标注保存为 `ami_public_manual_1.6.2.zip`，两路 WAV 按 `会议编号.Mix-Headset.wav`、`会议编号.Array1-01.wav` 放在同一目录。训练、开发及验收的操作均从工程目录运行。复跑现用版和标准 Mel 的验收示例如下。原常驻版取特征时加 `--raw-logmel`，用原常驻权重和 `03_实验与结果/results/bench/speech_events_20261204/trigger_profile.json` 评分。AMI 官方信号下载（https://groups.inf.ed.ac.uk/ami/download/）

```powershell
$Work = 'E:/codexproject/epv32_completion_20261204'
$Bench = '03_实验与结果/results/bench'
$Current = "$Bench/kws/continuous_noise_20261204"
$Standard = "$Bench/kws/conversation_mel_20261204"
python -B 02_验证与工具/tools/kws_conversation.py prepare --audio "$Work/ami" --split test --out "$Work/ami_current"
python -B 02_验证与工具/tools/kws_conversation.py evaluate --cache "$Work/ami_current" --split test --bundle $Current `
  --profile "$Current/trigger_profile.json" --out "$Work/current_recheck.json"
python -B 02_验证与工具/tools/kws_conversation.py prepare --audio "$Work/ami" --split test --standard-mel --out "$Work/ami_standard"
python -B 02_验证与工具/tools/kws_conversation.py evaluate --cache "$Work/ami_standard" --split test --bundle $Standard `
  --profile "$Standard/trigger_profile.json" --out "$Work/standard_recheck.json"
```

重做训练时，对相应特征分别准备 `train` 和 `development`，用 `training-windows` 导出真实会话训练窗口。Speech Commands 的取窗用 `02_验证与工具/tools/train_kws_events.py prepare`，开启 `--noise-reduction`，标准 Mel 同时开启 `--standard-mel`。两版均从上面的现用模型开始训练，用 `--conversation-windows` 加入真实会话窗口。原频带使用 6 轮、学习率 0.0005，标准 Mel 使用 7 轮、学习率 0.001，二者种子均为 20261221。在 `02_验证与工具/tools/kws_conversation.py fit` 提供开发回放、候选权重与 `current_dev.json` 即可重选触发设置。需要单独重编候选语音程序时，构建入口使用 `-PrepareOnly -KwsEventsBundle $Standard`。
