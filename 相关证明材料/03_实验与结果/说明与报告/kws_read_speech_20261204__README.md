# 独立英语朗读复放

在 40 名朗读者的 2 小时 3 分 50.985 秒无目标录音上，PYNQ-Z2 实测原常驻版误触发 **56 次（27.13 次/小时）**，混噪改进版 **24 次（11.63 次/小时）**。32 条含目标词原录音中，按自动对齐计分分别检出 **21 / 33** 和 **13 / 33** 个 `yes`。使用各自发布的录音处理和触发设置，两版实测与电脑整数参考一致，输入窗均为 1 秒，步长 250 ms。原常驻版逐窗输出（../edge_speech_20261204/resident_read_negative.txt） · 混噪版设备端对照（../edge_speech_20261204/read_negative_summary.txt）

| 实板与电脑整数复算 | 原常驻版 | 混噪改进版 |
|---|---:|---:|
| 29,720 窗无目标录音的总误触发 | 56 | 24 |
| 所用音频每小时误触发 | 27.13 | 11.63 |
| 输入窗跨原片段开头时的误触发 | 12 | 6 |
| 输入窗完全落在一条原录音内的误触发 | 44 | 18 |
| 仅计完全落在原录音内的输入窗，每小时误触发 | 22.02 | 9.01 |
| 32 条含 `yes` 的片段中出现触发 | 22 | 13 |

无目标录音实际参与计算的音频长 7,430.750 秒。只计完全落在单条原录音内的输入窗时，实际参与计算的音频长 7,194.500 秒。两项均按所用采样区间的并集算时长，重复覆盖的部分只算一次。

含目标词的测试共 758 窗。按触发窗的结束时间，将触发归给所在的 LibriSpeech 原片段或其后 1 秒静音。同一条出现多次触发仍计一次。原转写只提供片段级文字，表中是片段出现触发的次数。两套复放音频都来自有声书朗读，对话、现场噪声和其他录音设备仍需分别实测。原版无目标结果（software_old_negative.csv） · 新版无目标结果（software_noise_negative.csv） · 原版含词结果（software_old_yes.csv） · 新版含词结果（software_noise_yes.csv）

## 按自动对齐词位复算实板结果

用公开的 Montreal Forced Aligner 对齐资料重算同一批实板输出。对齐覆盖全部 32 条含词原录音的 33 个 `yes`。每条均按朗读者、章节和片段编号找到同一条原录音，按原样本数核对时长，逐样本核对录音内容，并将完整参考转写和对齐后的词序逐词核对一致。原词位由模型自动估计，尚未逐词人工核听。Loren Lugosch 发布的原始对齐，CC BY 4.0（https://doi.org/10.5281/zenodo.2619474） · 本次使用的 test_clean 分包与时间单位说明（https://huggingface.co/datasets/gilkeyio/librispeech-alignments）

| 同批 PYNQ-Z2 实板复放 | 原常驻版 | 混噪改进版 |
|---|---:|---:|
| 句级有触发的含词片段 | 22 / 32 | 13 / 32 |
| 按自动对齐词位命中 | 21 / 33（63.64%） | 13 / 33（39.39%） |
| 触发总数 | 23 | 13 |
| 未匹配任何目标词的触发 | 2 | 0 |

计分规则沿用合成连续语音先前的逐词条件。以触发窗结束时间匹配，从估计发音起点后 100 ms 到词尾后 500 ms，遇下一目标的可计分开始时间则在该时刻前截断。每词采用最早的匹配触发，每次触发至多给一个词计分。两版沿用已保存的实板输出和既定设置。逐词时间表（yes_word_alignment.csv） · 原常驻版逐词结果（board_old_yes_words.csv） · 混噪改进版逐词结果（board_noise_yes_words.csv） · 新版实板输出（../edge_speech_20261204/read_yes.txt）

逐词时间表中的 `word_index` 从 1 起计，其余时间数值为 16 kHz 采样位置，`clip` 相关时间相对于原片段，`wav` 相关时间相对于完整复放 WAV。逐词结果附有匹配的触发窗结束时间，单位为毫秒，空白表示未匹配。输入完整实板输出时，`score --words` 还报告词位区间的窗口数和最大的 `yes` 分数优势（目标分减去其余类最高分）。新版漏掉的 20 个词中，有 16 个至少在一窗严格排名第一。分类分数与触发的逐词对照（../edge_speech_20261204/reading_word_comparison.csv） · 原常驻版含词录音的实板输出（../edge_speech_20261204/resident_read_yes.txt）

## 录音与来源

使用 Vassil Panayotov、Guoguo Chen、Daniel Povey 和 Sanjeev Khudanpur 发布的 LibriSpeech `test-clean`。本次从 OpenSLR 在 Hugging Face 发布的同源文件读取 2,620 个带转写片段。音频来自 LibriVox 有声书，语料按 CC BY 4.0 发布。OpenSLR 项目页（https://openslr.elda.org/12/） · 原始论文（https://danielpovey.com/files/2015_icassp_librispeech.pdf） · 本次下载目录（https://huggingface.co/datasets/openslr/librispeech_asr/tree/main/clean/test） · 许可（https://creativecommons.org/licenses/by/4.0/）

- **无目标录音**先按朗读者编号、章节编号、片段编号升序排列。对每位朗读者，只选转写中没有作为独立单词出现的 `YES` 的片段，从前往后取到累计满 180 秒，保留使时长达到 180 秒的整条片段。共 949 条片段，来自 40 名朗读者的 55 章。按选取顺序直接拼接。948 处相接位置分别有 886 处原章节相邻片段、39 处朗读者切换、15 处章节切换、8 处跳过原录音。每条原片段内部保留自然语音，所有片段相接位置均由工具拼接。
- **含目标词录音**选取全部转写中含独立单词 `YES` 的原片段，共 32 条、15 名朗读者、20 章，转写中共 33 处 `YES`。原录音长 158.455 秒，按同样的顺序排列，每条后面加 1 秒静音，合计 190.455 秒。
- 两类录音保留原片段的 16 kHz 单声道 16 位 PCM 采样，每条原片段只用一次，由编号和转写决定选取结果。逐条录音与转写（recordings.csv） · 按朗读者汇总（readers.csv）

`recordings.csv` 的 `start_sample`、`end_sample` 为相对于各 WAV 的原音频起止采样编号，开始含在区间内，结束为下一位置。`score_until_sample` 包括该片段之后供触发用的静音，如果有。`splice_before` 记录前一片段到当前片段的连接方式。`clip` 是原始编号，可在 OpenSLR 的 `LibriSpeech/test-clean/<speaker>/<chapter>/` 目录找到同名 FLAC。结果文件中的 `trigger_end_ms` 是输入窗结束时间。

## 从工程目录重建和复放

音频放本机指定目录，工程内保留文件来源和结果。准备工具将原录音分批读取，临时用约 620 MB 磁盘，生成两份 WAV 后删除临时音频。

```powershell
$Corpus = 'E:/codexproject/epv32_edgespeech_corpus_20261204'
$Results = '03_实验与结果/results/bench/kws_read_speech_20261204'
New-Item -ItemType Directory -Force $Corpus | Out-Null
python -m pip install pyarrow soundfile
curl.exe -fL -o "$Corpus/test-clean.parquet" 'https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean/test/0000.parquet?download=true'
python -B 02_验证与工具/tools/kws_read_speech.py prepare --parquet "$Corpus/test-clean.parquet" --out $Corpus --manifest $Results
```

在 PYNQ-Z2 上分别复放两种配置和两份录音。每次复放沿用工程入口，对比板上计算和电脑整数参考的所有分类分数。

```powershell
$Old = '03_实验与结果/results/bench/speech_events_20261204/trigger_profile.json'
foreach ($Take in 'negative', 'yes') {
    $Wav = "$Corpus/read_speech_$Take.wav"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $Wav -TriggerConfig $Old -Capture "$Corpus/board_old_$Take.txt"
    & ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $Wav -SpeechEvents -Capture "$Corpus/board_noise_$Take.txt"
    foreach ($Version in 'old', 'noise') {
        python -B 02_验证与工具/tools/kws_read_speech.py score --manifest "$Results/recordings.csv" --take $Take --capture "$Corpus/board_${Version}_$Take.txt" --output "$Corpus/board_${Version}_$Take.csv"
    }
}
```

要重算自动对齐的逐词结果，先按上方命令获取两份含词实板输出，再下载与原录音对应的对齐分包。

```powershell
curl.exe -fL -o "$Corpus/librispeech_alignment_test_clean.parquet" 'https://huggingface.co/datasets/gilkeyio/librispeech-alignments/resolve/main/data/test_clean-00000-of-00001.parquet?download=true'
python -B 02_验证与工具/tools/kws_read_speech.py align-words --manifest "$Results/recordings.csv" --alignment "$Corpus/librispeech_alignment_test_clean.parquet" --wav "$Corpus/read_speech_yes.wav" --output "$Results/yes_word_alignment.csv"
foreach ($Version in 'old', 'noise') {
    python -B 02_验证与工具/tools/kws_read_speech.py score --manifest "$Results/recordings.csv" --take yes --capture "$Corpus/board_${Version}_yes.txt" --words "$Results/yes_word_alignment.csv" --word-output "$Results/board_${Version}_yes_words.csv"
}
```

在电脑上可用同一整数模型生成触发结果，再用 `score` 计算同一组指标。

```powershell
$OldModel = '03_实验与结果/results/bench/kws/wuzhen_50487971_pool2'
$NoiseModel = '03_实验与结果/results/bench/kws/continuous_noise_20261204'
foreach ($Take in 'negative', 'yes') {
    $Wav = "$Corpus/read_speech_$Take.wav"
    python -B 02_验证与工具/tools/kws_read_speech.py software --wav $Wav --bundle $OldModel --profile $Old --capture "$Corpus/software_old_$Take.txt"
    python -B 02_验证与工具/tools/kws_read_speech.py software --wav $Wav --bundle $NoiseModel --profile "$NoiseModel/trigger_profile.json" --capture "$Corpus/software_noise_$Take.txt"
    foreach ($Version in 'old', 'noise') {
        python -B 02_验证与工具/tools/kws_read_speech.py score --manifest "$Results/recordings.csv" --take $Take --capture "$Corpus/software_${Version}_$Take.txt" --output "$Results/software_${Version}_$Take.csv"
    }
}
```
