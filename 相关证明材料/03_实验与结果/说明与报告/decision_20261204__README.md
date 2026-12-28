# 自然会话漏词定位与单路触发复核

保留现用连续语音配置。旧三场会议中，耳麦和桌面阵列各有 53 个标注 `yes`。分类器曾将 `yes` 排在第一位的分别有 29、28 个，现用的触发分达到要求的只有 3、2 个，全部实际触发。取消触发间隔和重复触发限制，在这三场也不会多识别词。新试验调整的线性触发分在同一误触发预算下，开发命中从 5 降至 2，独立新会议两路都未命中。两轮结果均为电脑回放，现用配置此前在 PYNQ-Z2 上与电脑结果逐窗对照。此前设备端核对（../conversation_20261204/README.md#设备端核对）

## 现用分类器在哪一步漏词

沿用原评估方式，从词起点后 100 ms 到词尾后 500 ms 匹配，每次触发至多计一个目标。两路分别评分，原三场的无目标计分时长各为 2.497 小时。分类前一和前三统计同一个词的匹配时间内至少出现过一次的排名。第一名使用当前分类器的并列处理，前三用分数严格高于 `yes` 的类别数。表中分类排名是假设已知词位后的覆盖量，日常录音没有这个信息，也可能在其他时刻出现高排名。`达标` 指现用分类后分数单窗达到强条件，或相邻两窗达到弱条件，尚未应用触发间隔和重复触发限制。开发逐场诊断（development_diagnosis.csv） · 原三场逐场诊断（test_diagnosis.csv） · 独立新会议诊断（fresh_diagnosis.csv）

| 会议 | 通道 | 标注词 | 有匹配窗 | 分类第一 | 分类前三 | 触发分达标 | 实际命中 |
|---|---|---:|---:|---:|---:|---:|---:|
| EN2001b | 耳麦混音 | 24 | 24 | 15 | 22 | 3 | 3 |
| EN2001b | 桌面阵列 | 24 | 24 | 14 | 24 | 2 | 2 |
| EN2004a | 耳麦混音 | 19 | 18 | 11 | 17 | 0 | 0 |
| EN2004a | 桌面阵列 | 19 | 18 | 11 | 15 | 0 | 0 |
| EN2002a | 耳麦混音 | 10 | 10 | 3 | 9 | 0 | 0 |
| EN2002a | 桌面阵列 | 10 | 10 | 3 | 9 | 0 | 0 |
| 原三场合计 | 耳麦混音 | 53 | 52 | 29 | 48 | 3 | 3 |
| 原三场合计 | 桌面阵列 | 53 | 52 | 28 | 48 | 2 | 2 |
| IN1007 | 耳麦混音 | 15 | 15 | 7 | 11 | 0 | 0 |
| IN1007 | 桌面阵列 | 15 | 15 | 2 | 11 | 0 | 0 |

原三场的分类首位和前三覆盖量在两路接近，新会议的耳麦有 7 个词达到首位，阵列只有 2 个。原三场有 1 个目标在两路都没有可用的匹配窗。其余漏词均未达到现用触发分要求，其中有些已经排到分类首位。能够在标注附近排到首位表示分类分数含有相关信息，能否在大量非目标语音中分辨它，需要看固定误触发预算下的命中量。开发两场也只有阵列一例已达到分数条件却未实际触发。旧三场逐词结果（test_results.json） · 独立新会议逐词结果（fresh_results.json）

## 固定权重对照

保持现用 INT8 权重、特征、1 秒窗和 250 ms 步长。借鉴 TensorFlow Lite Micro 用过去窗口稳定连续分类的做法，使用单路的当前窗和过去两窗，每窗使用 12 类分数和 `yes` 对最高其他分数的差，线性分数共 39 个可训练系数。训练取 IN1008、EN2006a 的两路，各次推理独立使用一路。训练样本为 802 个正窗和 53,983 个负窗，使用类别平衡的 L2 逻辑回归，固定 `C=0.03`。系数转为整数后复用现有电脑端触发实现，保留原来的相邻两窗确认、重新启用条件和 5 窗触发间隔。强弱两个分数阈值相差固定的 16。训练、开发、原三场和新会议的说话人按 AMI 人员编号核对，组间无重叠。TensorFlow Lite Micro 示例代码（https://android.googlesource.com/platform/external/tensorflow/+/4ed0453e335/tensorflow/lite/micro/examples/micro_speech/recognize_commands.h） · AMI 官方录音及标注（https://groups.inf.ed.ac.uk/ami/download/） · 已有会话划分（../conversation_20261204/README.md）

开发用 EN2009b、IN1001，耳麦与阵列误触发上限分别为现用配置的 23、25 次，两路必须共用同一组设置。首轮只比较预定的 12 个分数百分位，无一同时达标。选两路最大超额最小的一组，依次比较总超额、总命中数、表现较差通道的命中数和总误触发数，得到强 51、弱 35，仅用于诊断。其后在读取独立会议结果之前，另用开发集覆盖从强阈值 −79 到 110 的 190 个整数，包括零触发的配置。87 个配置同时满足预算，按总命中数、表现较差通道命中数和总误触发数选得强 64、弱 48。后一档只复核 IN1007，未用于原三场。首轮设置及各档比较（development_selection.json） · 整数阈值比较（integer/development_selection.json）

各单元为「命中 / 误触发」，同组的词数和计分时长对每种配置相同。

| 录音与配置 | 耳麦混音 | 桌面阵列 |
|---|---:|---:|
| 开发两场，65 词，现用 | 4 / 23 | 1 / 25 |
| 开发两场，首轮选定 | 4 / 52 | 2 / 26 |
| 开发两场，整数阈值选定 | 2 / 10 | 0 / 3 |
| 原三场，53 词，现用 | 3 / 29 | 2 / 20 |
| 原三场，首轮选定 | 7 / 83 | 2 / 25 |
| IN1007，15 词，现用 | 0 / 5 | 0 / 2 |
| IN1007，首轮选定 | 0 / 13 | 0 / 2 |
| IN1007，整数阈值选定 | 0 / 0 | 0 / 0 |

首轮在原三场多识别的 4 个耳麦词，伴随同批耳麦多 54 次误触发。整数阈值选定后，两路在开发集都丢失了现用配置能识别的目标，在新会议也未增加命中。该会议为约 40 分钟的自然会话，两路对应同一批 15 个词。单场的零误触发无法判断长期误触发率。开发逐词对照（development_results.json） · 整数阈值开发逐词对照（integer/development_results.json） · 整数阈值新会议逐词对照（integer/fresh_results.json） · AMI 会议主题（https://groups.inf.ed.ac.uk/ami/corpus/nonscenariomeetings.shtml）

## 复跑

从工程目录运行。实验用 Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.9.0 和 threadpoolctl 3.6.0。AMI 官方手工标注压缩包 `ami_public_manual_1.6.2.zip` 和之前的 WAV 放在 `$DecisionAudio`。独立会议两路音频也可放在该目录，或者用 `$DecisionFresh` 补充其中缺少的文件。每次调用均通过同一份现用模型计算分类分数。实验入口（../../../../02_验证与工具/tools/kws_conversation_decision.py） · IN1007 官方录音目录（https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/IN1007/audio/）

```powershell
$DecisionAudio = 'E:/codexproject/epv32_completion_20261204/ami'
$DecisionWork = 'E:/codexproject/epv32_decision_20261204'
$DecisionFresh = "$DecisionWork/fresh"
$DecisionCache = "$DecisionWork/current"
$DecisionBundle = '03_实验与结果/results/bench/kws/continuous_noise_20261204'
$DecisionOptions = @('--bundle', $DecisionBundle, '--profile', "$DecisionBundle/trigger_profile.json", '--cache', $DecisionCache)

foreach ($DecisionSplit in @('train', 'development', 'test')) {
    python -B 02_验证与工具/tools/kws_conversation.py prepare --audio $DecisionAudio --split $DecisionSplit --out $DecisionCache
}

python -B 02_验证与工具/tools/kws_conversation_decision.py fit @DecisionOptions --out "$DecisionWork/percentile"
python -B 02_验证与工具/tools/kws_conversation_decision.py fit @DecisionOptions --out "$DecisionWork/integer" --all-integer-thresholds
python -B 02_验证与工具/tools/kws_conversation_decision.py evaluate @DecisionOptions --split test --out "$DecisionWork/percentile"

foreach ($DecisionMode in @('percentile', 'integer')) {
    python -B 02_验证与工具/tools/kws_conversation_decision.py evaluate @DecisionOptions --split fresh `
        --audio $DecisionAudio --fresh-audio $DecisionFresh --out "$DecisionWork/$DecisionMode"
}
```
