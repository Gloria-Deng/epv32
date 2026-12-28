# 第 9 天　四种正式入口的耗时

PYNQ-Z2 工作在 30.303 MHz。每种入口在同一会话内先执行一次，再连续测 20 次。交替入口把同一张照片和同一段单词音频轮流送入同一份 FPGA 配置，两类分别统计。共记录 105 个请求。每个数值对应单文件请求，从电脑开始准备输入到收到板端结果，建立连接、装载位流和初始化定位器在计时之前。

| 入口 | 首次请求 ms | 随后 20 次中位 ms | 随后 20 次 P95 ms | 电脑准备中位 ms | 板上请求往返中位 ms | RISC-V 周期中位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通鹿图，10×10 均衡 | 25.16 | 6.05 | 6.52 | 0.58 | 5.30 | 29,226 |
| 夜间原图，已知框，12×12 | 65.63 | 47.24 | 50.86 | 41.14 | 6.32 | 42,271 |
| 同一夜间原图，自动航拍取景，12×12 | 88.33 | 60.25 | 66.03 | 54.41 | 5.45 | 42,275 |
| 图像与语音交替时的鹿图 | 23.02 | 6.76 | 7.54 | 0.84 | 5.75 | 29,226 |
| 图像与语音交替时的单词 yes | 15.87 | 6.82 | 7.33 | 0.83 | 5.99 | 39,196 |

同一张夜间照片自动取景比提供现成框多约 13 ms。两条道路路径的主要耗时都在电脑读图和准备输入。板上请求往返含通信、ARM 等待及芯片推理，各列中位数单独计算。这组数值反映指定输入与本机连接。105 个请求明细（entry_times.csv） · 测量程序（measure_entries.ps1）

## 连续录音

38 分 49 秒录音使用正式语音配置，PYNQ ARM 提取特征，RV32IM 分类并判断触发。9,313 个窗口出现 74 次触发。与电脑逐项对照的 111,756 个类别分数及 9,313 个触发决定全部一致，板端处理共 96.96 s。这里验证加宽后的数值一致性。语音识别质量需要真实词标注才能评价。实板输出（long_recording.txt）

在工程目录运行以下命令。`$cred` 指向本机已有的板卡登录文件。更换夜间测试图时，把对应的像素框通过 `-RoadBox` 同时传入。

```powershell
./03_实验与结果/results/bench/image_day9_entry_timing_20261206/measure_entries.ps1 -OutputCsv E:/codexproject/entry_times.csv -CredentialPath $cred
./02_验证与工具/tools/run_shared_inference.ps1 -SpeechProfile official -SpeechReplay E:/codexproject/epv32_speech_events/test/continuous.wav -OnDevice -VerifyDevice -OverlayDirectory 03_实验与结果/results/pynq_z2/image10_wide_vrf_30mhz -CredentialPath $cred
```
