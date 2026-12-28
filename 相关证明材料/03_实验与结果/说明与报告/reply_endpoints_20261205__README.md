# 短促 `yes` 的词尾复核与整数实现

在原连续语音分类器旁增加一个词尾模型。每 50 ms 比较截至当前时刻的 240、360、520 ms 三段音频，每段分四部分，每部分取 16 个频带的相对能量，得到 64 个整数。模型有 16 个隐层单元，分别给 `yes`、`yeah` 等回应、`guess` 等相似尾音及其他声音打分。比较两种训练时刻。第一种覆盖词尾至后续 260 ms。第二种集中在词尾前后 80 ms。候选复核还读取原模型在同一时刻的 `yes` 分差。 特征（endpoint_features.py） · 训练（fit_endpoints.py） · 词尾监督的公开研究（https://www.microsoft.com/en-us/research/wp-content/uploads/2020/04/ICASSP2020_Max_pooling_KWS.pdf）

以十一场 AMI 训练会议的真实词位和近音词为主。补充对照为 768 个训练命令分别生成两个时长在 170–310 ms 的频带版本，再混入训练会议的非目标片段，加入 6,144 个正例和 6,144 个对应背景负例。每种取法以两个随机种子训练。五场开发会议及两份混噪开发录音用于选定模型和阈值，共比较 24 套整数权重。逐房间误触发和两份开发混噪录音的要求同时满足时，短词没有净增益。固定选出的增广模型之后才运行六场新会议的桌麦录音。训练、开发和新录音没有重合的说话人。 会议划分（meeting_plan.json） · 选定设置（selected.json） · AMI 数据与标注（https://groups.inf.ed.ac.uk/ami/download/）

## 电脑整数结果

六场新会议有 33 个真实 `yes`，其中 7 个不超过 275 ms。下表前三行是逐房间误触发次数，四套均未命中这 33 个词。补做的两种复核沿用前面已选的词尾权重和复核门槛。保留强分使用原触发网络既有的强触发分 72。

| 录音或指标 | 正式版 | 允许新增触发 | 仅复核已有触发 | 仅复核，保留原强分 |
| --- | ---: | ---: | ---: | ---: |
| Idiap 新会议 | 10 | 2 | 2 | 9 |
| 爱丁堡新会议 | 11 | 0 | 0 | 9 |
| TNO 新会议 | 2 | 0 | 0 | 2 |
| 原混噪录音总命中，192 个 | 68 | 73 | 67 | 68 |
| 原混噪段命中，96 个 | 28 | 28 | 28 | 28 |
| 原混噪录音两类误触发 | 6 / 0 | 6 / 1 | 5 / 0 | 6 / 0 |

仅复核且保留原强分时，新会议误触发从 23 次降到 20 次。另复查上一批六场会议，误触发从 21 次降到 19 次，5 个既有命中时刻保留。对完整原混噪录音从命令入口重放，74 个触发时刻逐项保持。允许新增触发的方案多认出 5 个命令，含目标词段额外触发也多 1 次。正式赛用配置继续使用现版。 新会议逐场（new_meetings.csv） · 上一批会议复查（previous_meetings.csv） · 只用自然会话训练的对照（natural_only.csv）

## 处理器实现

同一整数头可用普通 C 或 RV32IM 扩展点积。向量版本使用现有 `VDOT8`。从当前 RTL 重建仿真程序，取实际录音生成的 576 个 64 字节输入执行裸机固件，2,304 个分类分数逐项等于电脑整数结果。每段平均 777.49 周期。这里计的是整数头执行时间，三个时长的特征提取、复核的等待和整段音频的端到端耗时尚未实板测量。 核代码（reply_endpoint.c） · 仿真结果（endpoint_verification.csv） · 复验程序（verify_endpoint_rtl.py）

## 任意 WAV 上的整数重放

从项目根目录运行。该入口不读取转写或词位，输出原触发时刻及保留原强分后的触发时刻。

```powershell
$study = '03_实验与结果/results/bench/reply_endpoints_20261205'
$wav = 'E:/codexproject/epv32_speech_events/test/continuous.wav'
python -B "$study/replay_endpoint.py" --wav $wav --weights "$study/endpoint_weights.npz" `
  --selection "$study/selected.json" --out E:/codexproject/epv32_reply_endpoints_20261205/events.json
```

板卡网络地址仍未恢复。新候选尚未完成整段 WAV 实板复验，上一轮中断前的实板片段记录另存。 上次实板进度（../short_reply_sampling_20261205/board_progress.csv）
