# 按真实词位训练的连续语音识别

继续采用现用配置。按开发结果选中的词位模型，在两场首次评分的会议上两路均未命中，误触发也多于现用版。另一初始权重得到的模型在耳麦命中数持平、阵列少命中一词，两路误触发均增加。比较使用电脑整数推理。

以下每格为「命中 / 误触发」。开发与留出分别有 65 个标注词，两路麦克风录的是同一批词。留出每路包含 4,744.510 秒无目标时段。

| 配置 | 开发耳麦 | 开发阵列 | 留出耳麦 | 留出阵列 |
|---|---:|---:|---:|---:|
| 现用连续语音 | 4 / 23 | 1 / 25 | 2 / 6 | 2 / 3 |
| 从现用连续语音权重开始，开发入选 | 3 / 11 | 1 / 5 | 0 / 8 | 0 / 5 |
| 从 Speech Commands 单条录音权重开始 | 2 / 13 | 1 / 10 | 2 / 18 | 1 / 7 |

留出集中，耳麦误触发依次为 4.553、6.070、13.658 次/小时，阵列为 2.276、3.794、5.311 次/小时。第二个训练起点在留出耳麦改对 1 个、改漏 1 个，在阵列改对 1 个、改漏 2 个。开发中减少的误触发在留出会议没有复现。现用留出逐词结果（fresh_current.json） · 入选模型留出逐词结果（fresh_meeting.json） · 另一起点留出逐词结果（fresh_commands.json）

## 训练与选择

使用 AMI 官方逐词转写。四场训练会议 IN1008、EN2006a、IS1008d、TS3008d 共标注 255 个 `yes`。两路合计 27,308 个一秒窗，其中正窗 842 个，负窗 26,466 个。负窗包含 4,774 个含 `yeah`、`guess`、`less` 等近音词的窗口，以及现用分类器分差较高的无目标窗和随机背景窗。训练窗以 250 ms 移动。开发保留 EN2009b、IN1001。留出为 ES2004b、TS3009b，分别对应 20、45 个目标词，其八名说话人与既有训练、开发、评估所用会议均无共同人员编号。训练样本分布（training_samples.json） · AMI 官方标注（https://groups.inf.ed.ac.uk/ami/download/） · ES2004b 官方音频（https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2004b/audio/） · TS3009b 官方音频（https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/TS3009b/audio/）

沿用一秒输入和原有 16 频带特征，让原声学网络的五个卷积层参与训练。新识别层每次看连续三个声学输出帧，并在距窗口末端约 178–418 ms 的九个位置独立评分。训练时，正窗只奖励靠近标注词中点的位置，负窗集中惩罚评分最高的声音。两种预训练权重使用相同训练窗、顺序和 18 轮更新。分别用训练组随机取出的 2,048 窗换算为 INT8 权重。新识别层包含 48 个 INT8 权重、一个 32 位偏置和一次右移。两套导出权重的五个卷积层都与现用版有差异。训练代码（../../../../02_验证与工具/tools/train_kws_aligned.py） · 起点一整数权重（meeting/integer_model.npz） · 起点二整数权重（commands/integer_model.npz） · Google Research 连续语音实现（https://github.com/google-research/google-research/tree/master/kws_streaming） · 难判负例和时间最大值训练论文（https://www.microsoft.com/en-us/research/uploads/prod/2020/04/ICASSP2020_Max_pooling_KWS.pdf）

两个候选都只用开发录音选择触发设置。耳麦和阵列的误触发分别限制在现用版的 23、25 次以内，先比较两路合计命中数，再比较命中较少的一路，最后选误触发较少的设置。两套设置固定后才对留出评分。留出中 65 个词的结果说明这次改法未改善已观察到的漏词，进一步估计不同房间和说话人的表现需要更多独立会议。开发设置和各轮训练损失（selection.json） · 现用开发逐词结果（development_current.json） · 起点一开发逐词结果（meeting/development.json） · 起点二开发逐词结果（commands/development.json）

## 复跑

从工程源库运行。Python 3.11.9、NumPy 2.4.6、PyTorch 2.14.0 CPU。将 `$original` 指向 AMI 官方手工标注压缩包和原有录音目录，`$prior` 指向上次试验下载的 AMI 录音。两场新会议的四份录音按官网下载的文件名保存到 `G:/我的云端硬盘/CIE高校/01_复现数据/图像与语音补充/epv32_aligned_speech_20261204/audio`。

```powershell
$work = 'E:/codexproject/epv32_aligned_speech_20261204'
$original = 'E:/codexproject/epv32_completion_20261204/ami'
$prior = 'E:/codexproject/epv32_temporal_size_20261204/ami'
$current = '03_实验与结果/results/bench/kws/continuous_noise_20261204'
$commands = '03_实验与结果/results/bench/kws/wuzhen_50487971_pool2/model.pt'
$annotations = "$original/ami_public_manual_1.6.2.zip"
$scriptPath = '02_验证与工具/tools/train_kws_aligned.py'

foreach ($split in @('train', 'development')) {
  python -B $scriptPath prepare --split $split --audio $original $prior --cache "$work/features"
}
python -B $scriptPath fit --cache "$work/features" --annotations $annotations `
  --current $current --commands $commands --out "$work/fit"
python -B $scriptPath prepare --split fresh --audio "G:/我的云端硬盘/CIE高校/01_复现数据/图像与语音补充/epv32_aligned_speech_20261204/audio" --cache "$work/features"
python -B $scriptPath evaluate --cache "$work/features" --annotations $annotations `
  --current $current --out "$work/fit"
```
