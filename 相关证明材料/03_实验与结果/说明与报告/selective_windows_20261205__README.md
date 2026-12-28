# 连续语音的选择性补窗

## 实板结果

六场新会议覆盖 Idiap、爱丁堡、TNO，共 20 名说话人、71 个目标词，其中 21 个不超过 275 ms。重训时为留出说话人排除 `IB4004`、`IS1008c`、`IS1008d` 三场训练会议和 `TS3012b` 一场开发会议。六份 WAV 及说话人均未参与此次声学重训和单规则选参。另复测同一份原混噪录音。底层分类和原 250 ms 触发都由板上 RISC-V 执行。补窗只把需要的额外窗口发给 RISC-V 计算，电脑根据板上分数合并触发。会议和说话人划分（meeting_plan.json） · AMI 官方下载（https://groups.inf.ed.ac.uk/ami/download/）

| 方案 | Idiap 命中 / 误触发 | 爱丁堡命中 / 误触发 | TNO 命中 / 误触发 | 原混噪总命中 | 混噪命中 | 两类误触发 |
|---|---:|---:|---:|---:|---:|---:|
| 250 ms 同划分词尾重训 | 1 / 9 | 0 / 7 | 0 / 2 | 68 / 192 | 28 / 96 | 6 / 0 |
| 选择性补窗，粗窗和补窗共用抑制时间 | 2 / 10 | 0 / 8 | 0 / 2 | 81 / 192 | 34 / 96 | 9 / 0 |
| 两种声学条件都支持同一段时补窗 | 1 / 9 | 0 / 7 | 0 / 2 | 70 / 192 | 28 / 96 | 6 / 0 |

三个实板方案的短词均命中 1 / 21。第二项在 Idiap 多认出一个 540 ms 的 `yes`，但两个房间各增加 1 次误触发。单纯把补窗触发叠加到原触发时，原混噪的含目标词段额外触发增加 4 次。共用抑制时间后回到 0 次。第三项各房间结果与 250 ms 对照相同，原混噪多认出 2 个。两种声学条件分别用开发集确定；在查看单规则的本批结果后构建组合规则，同一批录音用于复验。逐房间结果与各候选（comparison.csv） · 新增命中（newly_recognized.csv） · 新增误触发与邻近词（changed_false_triggers.csv）

## 补窗代价

继续每 250 ms 取一秒窗。如果粗窗的 `yes` 分数和相邻窗支持可能的命令，就回查自上一窗以来的四种 50 ms 错位窗口。每个错位都保留原 250 ms 间隔的历史。较宽松的方案结合词尾分数、相邻窗口是否支持及共享抑制时间；组合方案要求高声学分规则与历史连续确认规则都认可同一 250 ms 段。每套各在开发录音上确定参数。算法（select_windows.py） · 高声学分参数（high_fit_selection.json） · 连续确认参数（confirmed_fit_selection.json） · 组合参数（agreement_selection.json） · 可借鉴的分阶段语音定位（https://www.isca-archive.org/interspeech_2022/yang22n_interspeech.pdf）

七份录音共有 66,741 个粗窗。较宽松规则实际回查 384 段，新增 4,488 个分类窗，RISC-V 周期增加 6.72%。组合规则回查 366 段，新增 4,384 个分类窗，周期增加 6.57%。两次补窗的板上分类分数均逐项等于电脑整数复算，最后触发时间也一致。这里测的是实板推理周期。音频离线读入电脑并发送整数特征，合并触发也在电脑上执行。宽松方案逐录音周期（board_cost.csv） · 组合方案逐录音周期（agreement_board_work.json） · 板上原始读取（board_records.zip）

## 短词仍欠缺的声学支持

对这 21 个短词排查完整 50 ms 窗口。只有 `IB4010` 中一个 220 ms 的短词在任一错位满足原触发条件。250 ms 正常运行已经认出它。完全加密到 50 ms 时，短词依旧是 1 / 21，三个房间的误触发分别从 9、7、2 次增至 20、19、4 次。其余 20 个短词在当前权重和确认条件下都没有可用的细窗。21 个短词中有 14 个与他人的声音重叠。另一种把每段粗窗替换为词尾最明显的一个细窗，也没有多认出短词，原混噪误触发为 8 次。短词可用窗口逐词检查（short_opportunities.csv） · 全段统一加密复算（dense_comparison.csv） · 单窗替换程序（replace_window.py）

赛用继续使用已发布的 15 ms 词尾重训选项。本次同划分对照的混噪 68 / 192 和 28 / 96 与已发布版 72 / 192 和 29 / 96 分别记录。待验证方向是让重叠发言中的目标词在声学模型里获得足够的分数，再对有足够声学支持的短段补窗。已发布的三房间版本（../short_landmark_20261205/README.md）

## 复跑

从源码目录运行。`$work` 指向录音和工作目录，`$audio` 指向六份 AMI `Array1-01.wav` 所在文件夹，`$mixed` 指向 `continuous.wav` 和相应词位所在的目录。按 会议划分（meeting_plan.json） 的顺序提交六场，再提交原混噪录音，生成七份 `coarse_windows_N.txt`。将 `board_records.zip` 解压到工作目录也可复用已经板上核对的粗窗。`$ami` 和 `$icsi` 分别为 AMI 和 ICSI 的人工标注压缩包。

```powershell
$study = '03_实验与结果/results/bench/selective_windows_20261205'
$controls = "$study/frication_bundle"
$items = @('IB4010','IB4003','EN2001d','ES2011a','TS3012c','TS3012d')
$wavs = @($items | ForEach-Object { Join-Path $audio "$_.Array1-01.wav" })
$wavs += Join-Path $mixed 'continuous.wav'
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -KwsEventsBundle $controls -OutputDirectory "$work/board"
Copy-Item -LiteralPath '03_实验与结果/results/pynq_z2/speech_frication_30mhz/epv32_pynq.bit','03_实验与结果/results/pynq_z2/speech_frication_30mhz/epv32_pynq.hwh' -Destination "$work/board/shared"
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wavs -SpeechEvents -SpeechBundle $controls -OverlayDirectory "$work/board/shared" -Capture "$work/coarse_windows.txt"
python -B "$study/cache_windows.py" --ami $ami --icsi $icsi --meeting-plan "$study/meeting_plan.json" --audio $audio --command-test $mixed --bundle '03_实验与结果/results/bench/kws/continuous_noise_20261204' --out "$work/cache" --split test
```

用已有板卡登录文件给实验程序建立连接。按以下方法复验组合规则，改用 `selection.json` 可复验较宽松方案。

```powershell
$boardCredential = Import-Clixml -LiteralPath (& ./02_验证与工具/flow/pynq_z2/resolve_board_credential.ps1)
$env:EPV32_DEMO_USER = $boardCredential.UserName
$env:EPV32_DEMO_PASSWORD = $boardCredential.GetNetworkCredential().Password
try {
    python -B "$study/sparse_board.py" --ami $ami --icsi $icsi --meeting-plan "$study/meeting_plan.json" --audio $audio --command-test $mixed --work $work --bundle $controls --selection "$study/agreement_selection.json" --overlay "$work/board/shared" --out "$work/selective_board"
} finally {
    Remove-Item Env:EPV32_DEMO_USER,Env:EPV32_DEMO_PASSWORD
}
```

