# 端侧神经网络加速芯片工程验收

2026 年 12 月 4–5 日，PYNQ-Z2，实测时钟 30.303 MHz。正式图像仍用 10×10 同权重做低分差图片的水平镜像复算。固定双权重在三个来源取得更高的总正确数，在 CIFAR-10.2 下降。自然会议词尾配置可在同一套工程中选择，普通短语音与连续事件分别使用各自的模型。

## 同一块板上的图像结果

| 测试来源 | 图片数 | 正式同权重 | 固定双权重 | 按分差加权候选 |
|---|---:|---:|---:|---:|
| CIFAR-10 官方 | 10,000 | 6,140 | 6,235 | 6,200 |
| CIFAR-10.1 v6 | 2,000 | 966 | 980 | 980 |
| CIFAR-10.2 | 2,000 | 984 | 963 | 964 |
| STL-10 的九个共同类别 | 7,200 | 3,609 | 3,670 | 3,654 |

STL-10 是本次首次使用的来源。正式和双权重均在板上跑完整批，分别核对首遍、镜像贡献、最终分数、复算决定及类别。其余三组使用工程中已有的逐图板上结果，已与电脑整数计算重新核对。按分差加权的候选在开发集只比固定双权重多认对 5 / 4,000，表中最后一列均由电脑对板端分数计算。正式与双权重在新来源均复算 4,242 张，板内平均用时分别为 **1.8380 ms、1.8309 ms**，第 95 百分位分别为 70,436 和 70,149 周期。新图源正式版（stl_default.txt） · 新图源双权重（stl_replay.txt） · 独立计算与规则选择（../image_transfer_20261204/README.md）

STL 原图为 96×96，排除原数据中的猴子，九个共同类别各 800 张；模型保留十路输出，判为青蛙一律计错。全部 7,200 张的批量输入与逐张从 PNG 进入工程的十乘十整数像素一致。双权重比正式版纠正 459 张、另改错 398 张。汽车从 575 增至 603，卡车从 373 降至 362，猫从 239 降至 224，狗从 206 增至 231。评测入口现会直接列出每一类首遍、最终正确数、镜像纠正与改错数量及最常见的最终误判。正式逐图（stl_default.csv） · 双权重逐图（stl_replay.csv） · Stanford 的数据说明（https://cs.stanford.edu/~acoates/stl10/）

## 连续语音

正式语音识别洁净或混噪命令词。在历史 9 场自然远场会议中，正式与 15 ms 词尾分支均只命中 1 / 105，其中 20 个短促词均漏掉；词尾分支把误触发由 19 次降到 14 次。普通短 WAV 用独立的十二类分类模型。加速词尾计算解决 ARM 侧用时。自然会议的逐词结果（../short_yes_20261204/README.md） · 词尾计算及输入字节对照（../suffix_stream_20261204/README.md）

同一份 2,329.181 秒的混噪 WAV，两次都上传一次，由板上 ARM 提取特征，EPV32 分类与触发。保持 250 ms 步长和权重时，首窗独立计算，后续从文件最多一次取八窗合算词尾频谱。所有 9,313 个窗口的时刻、分类分数、触发、请求编号与芯片周期逐项相同。板内读取、特征、分类与输出的合计从 **186.110 秒降至 174.636 秒，缩短 6.17%**。网络上传另计，两次耗时分别为 29.579 秒和 7.536 秒。单板本次比较只把芯片和 ARM 内部计时用于算法的提速结论。原版（speech_before.txt） · 优化版（speech_after.txt） · 两种步长及官方图片的原始输出（board_outputs.zip）

| 15 ms 词尾设置 | 录音窗数 | ARM 特征时间 | 板内整段时间 | 目标命中 | 混噪命中 | 无目标段误触发 / 含目标段额外触发 |
|---|---:|---:|---:|---:|---:|---:|
| 原逐窗实现，250 ms | 9,313 | 157.498 s | 186.110 s | 68 / 192 | 28 / 96 | 6 / 0 |
| 现用实现，250 ms | 9,313 | 146.361 s | 174.636 s | 68 / 192 | 28 / 96 | 6 / 0 |
| 实验实现，240 ms | 9,701 | 126.828 s | 156.978 s | 64 / 192 | 24 / 96 | 9 / 1 |

240 ms 等于主特征的 8 个帧间隔、词尾特征的 16 个帧间隔，两个窗口可以复用相同位置的频谱。完整录音的 FFT 合计从 512,236 次降至 232,862 次。窗口终点改变后混噪命中也改变，所以正式与现有词尾预设均保留原步长。九场会议按新终点独立在电脑重算，总命中从 1 到 2，误触发同为 14，短词仍为 0 / 20。240 ms 实板输出（speech_240.txt） · 250 ms 混噪计分（speech_scores.json） · 240 ms 混噪计分（scores_240.json） · 九场会议逐场对照（../suffix_stream_20261204/hop_comparison.csv）

## 日常输入与处理器

一次连接顺序处理鹿图、短语音、鹿图、连续 WAV 和 CIFAR-10.1 的 2,000 张图片。所选的双权重图像程序认对 980 张，三次普通输入分别返回 `deer`、`yes`、`deer`，15 ms 语音分支的触发由 EPV32 完成。五套连续语音预设另各处理同一份 3.25 秒 WAV，分别得到 10 窗，每套的 120 个分数及 10 个触发决定均与电脑参考一致。混合输入运行记录（mixed_inputs.txt） · 混合输入中的逐图结果（mixed_images.csv） · 五套语音预设（all_profiles.txt）

从单独解压的工程运行正式模型。CIFAR-10 完整测试集认对 **6,140 / 10,000**，其中 5,437 张复算，平均 **54,065.66 周期 / 1.7842 ms**。Speech Commands v0.02 十二类短语音测试认对 **3,668 / 4,890**，58,680 个分数全部与整数参考一致，单条中位数为 39,196 芯片周期。Verilator 重编后通过 RV32UI 42 项、RV32UM 8 项、RV32MI 16 项。指令参考模型 386 项、AutoTile 29 项均通过，19 条自定义指令的编码在 RTL、实际编译输出与参考模型中一致。正式图像和语音的实板结果（official_sets.txt） · 处理器与代码生成检查（core_checks.txt）

## 从独立目录重建 FPGA

旧工程从空目录构建时，Vivado 需要原电脑另存的板卡定义。本版随包提供 XilinxBoardStore 中的 TUL PYNQ-Z2 定义。分别使用原电脑的板卡定义和包内板卡定义，Vivado 2026.1 在两个独立输出目录中从源码综合、布局布线。两次生成的 **1,011,391 个 32 位 FPGA 配置字全部一致**。两次使用的五个 RISC-V 固件也都与发布文件逐字节一致。两次独立构建的比较（two_independent_builds.txt） · 随包板卡文件及许可（../../../../02_验证与工具/flow/pynq_z2/board_files/README.md）

正式入口采用这次重建的 `03_实验与结果/results/pynq_z2/release_30mhz`。在这份 FPGA 配置上复跑 10,000 张正式图片，与上一归档配置逐图比对，所有分类分数、复算选择、芯片周期和三段内核周期均相同。普通语音在 4,890 条录音仍然认对 3,668 条。常驻程序 21,316 字节，49,152 字节片上 RAM 中给栈留出 21,228 字节。板内周期和电脑整批等待分别计时。源码重建后实板运行（standalone_board.txt） · 新正式配置（../../pynq_z2/release_30mhz/） · 片上存储（../../pynq_z2/release_30mhz/resident_memory.txt）

| 正式 30 MHz 设计 | LUT | 寄存器 | 块 RAM | DSP | 建立 / 保持余量 |
|---|---:|---:|---:|---:|---:|
| 上次归档的预编译配置 | 12,859 | 4,079 | 13 | 20 | 1.961 / 0.046 ns |
| 本次从源码重建的配置 | 12,867 | 4,079 | 13 | 20 | 0.522 / 0.018 ns |

上一归档和本次重建的配置数据有差异。选择重建版作为新的正式配置，是因为它可用随包源码和板卡定义复现，当前时钟满足时序，整套图像和语音实测结果相同。上一版文件保存在 `resident_30mhz`。15 ms 等词尾分支使用带额外 32 字节输入的专用 FPGA 配置。新布线时序（timing_summary_routed.rpt） · 放置资源（utilization_placed.rpt） · 与此前归档的直接对照（standalone_build.txt）

## 使用方法

以下命令从源码根目录或解压目录运行。本报告的正式图像数字对应 `-HighResolution -Balanced`。只传入 `-InputPath` 时，脚本沿用 8×8 常规档。若解压在工作区之外，可在命令末尾加 `-CredentialPath` 指向已有的板卡登录文件。

```powershell
$short = (Get-ChildItem '03_实验与结果/results/bench/kws/samples/wavs/yes' -Filter '*.wav' | Select-Object -First 1).FullName
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath @('demo/pynq_z2/deer_test26.png', $short)

$wav = 'E:/codexproject/epv32_speech_events/test/continuous.wav'
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay $wav -SpeechProfile frication-15ms -OnDevice -VerifyDevice

$data = 'G:/我的云端硬盘/CIE高校/01_复现数据/图像与语音补充/epv32_image_transfer_20261204/stl10-test-cifar9.npz'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -ImageTestPath $data -ImageResults ./images.csv
```

`-SpeechProfile` 同时选择事件固件、特征布局和触发设置。正式命令词用 `official`，会议词尾用 `meeting-suffix`，跨房间命令词用 `crossroom-command`，声学重训用 `acoustic-retrained`，15 ms 词尾用 `frication-15ms`。在同一次调用中，可另外指定 `-OverlayDirectory 03_实验与结果/results/pynq_z2/image_replay_30mhz` 使用双权重图像，也可以继续使用原有的显式配置参数。随包的已知目录会按需要配套支持词尾输入的 FPGA 配置。新图片来源的下载、类别映射与转换由独立脚本完成。图像准备和复跑（../image_transfer_20261204/README.md） · 推理入口（../../../../02_验证与工具/tools/run_shared_inference.ps1）

重建默认配置可执行 `& ./02_验证与工具/tools/build_shared_inference.ps1 -OutputDirectory E:/codexproject/epv32_release`。生成的 `shared` 子目录含可加载的 FPGA 配置、固件、时序和资源报告。板端运行环境为 Python 3.10.4、NumPy 1.21.5、SciPy 1.8.0，电脑推理为 Python 3.11.9。构建程序（../../../../02_验证与工具/tools/build_shared_inference.ps1） · 首次连接及工具路径（../../../../02_验证与工具/flow/pynq_z2/README.md）

