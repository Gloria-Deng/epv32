# 相邻帧语音分支、图像尺寸与卷积复验

正式版采用 10×10 第二层卷积展开，保留现用连续语音。10×10 均衡档在 CIFAR-10 官方测试认对 **6,140 / 10,000**，平均板内用时从 **1.8651 降到 1.7842 ms**。固定权重和镜像阈值 10，全部图像的类别分数和复算决定逐张一致。

## 自然会议

用 AMI 的官方词位检查原三场会议。耳麦有 29 个 `yes` 至少一窗分类第一，实际触发 3 个。26 个漏词中，24 个与同说话人的前词或后词相隔至多 120 ms，11 个与其他说话人的字词时间相交，发音标注长度在 200 ms 以内的有 0 个。这三类可能重合。阵列同样有 26 个分类第一但漏触发，三项分别是 23、12、1。相邻及重叠来自转写时间，逐词表保留了邻词、间隔、各词的最佳分差与触发时间。逐词结果（word_diagnosis.csv） · AMI 官方录音与标注（https://groups.inf.ed.ac.uk/ami/download/）

训练加入 IS1008d、TS3008d 并保留 IN1008、EN2006a。新加入的是 AMI 有指定主题的自由会话，旧两场保留原自然会议来源。固定 EN2009b、IN1001 为开发组。原三场及 IN1007 用于回顾，新的 IS1009d、TS3011b 在选择候选后才评分。各组按 AMI 人员编号检查无共同说话人，同一场的两路麦克风留在同一组。35,183 个训练窗中，1,544 个为目标窗。负例含 4,744 个针对转写中 `yeah`、`yep`、`guess`、`less`、`test` 等词的窗口，另外补入原分类器分差接近的无目标窗。会议与说话人（meeting_groups.json） · 训练窗统计（training_windows.json）

轻量分支读第二个逐点卷积的最后 18 帧，在每两个相邻的通道变化上做四组整数卷积。相邻帧变化由向量减法计算，乘加复用现有 `VDOT8`。16 个短片段分成前、后两组取最大响应，再与原 12 类分数一起为 `yes` 评分。分支新增 184 字节权重和偏置，八个 32 位池化结果占 32 字节。沿时间做局部卷积的思路参考了 TC-ResNet。原模型权重固定，两次仅改变新增分支初始化，整数时序分支及触发分数均可由实板执行。训练入口（../../../../02_验证与工具/tools/train_kws_temporal.py） · 板端分支（../../../../01_设计源码/sw/kws/kws_temporal.h） · TC-ResNet 原论文（https://www.isca-archive.org/interspeech_2019/choi19_interspeech.pdf）

同一场会议的耳麦和阵列覆盖相同的目标话语。以下各单元为「命中 / 误触发」。开发的耳麦和阵列误触发上限是现用版的 23、25 次。新会议每路各约 1.128 小时无目标时段，有 119 个目标词。

| 配置 | 开发耳麦 | 开发阵列 | 新会议耳麦 | 新会议阵列 |
|---|---:|---:|---:|---:|
| 现用 | 4 / 23 | 1 / 25 | 2 / 3 | 0 / 1 |
| 时序分支起点 20261221 | 2 / 18 | 2 / 2 | 1 / 2 | 0 / 0 |
| 时序分支起点 20261222 | 2 / 8 | 0 / 2 | 0 / 0 | 0 / 0 |

新会议的耳麦误触发分别为 2.660、1.773、0 次/小时，阵列为 0.887、0、0 次/小时。第一起点的新会议单次命中延迟为 350 ms。两次训练的命中在开发与验收上都低于现用设置，交付沿用现用连续语音模型和触发参数。开发设置（selection.json） · 现用逐词验收（test_current.json） · 起点一（voice_20261221/test.json） · 起点二（voice_20261222/test.json）

在 IS1009d 上，两种初始化各完整运行耳麦和阵列 WAV。每次 7,775 窗，四次的 373,200 个分数、窗口时刻和触发均与电脑复算一致。第一起点在耳麦命中 1 / 70，阵列为 0 / 70。第二起点两路都是 0 / 70。两组在这场会议均无误触发。独立重建的现用版用相同 WAV 复验，耳麦命中 2 / 70、误触发 2 次，阵列命中 0 / 70、误触发 1 次。现用版另有 186,600 个实板分数与电脑逐窗一致。时序分支版分类平均每窗约 41,678–41,685 周期，现用分类为 38,814 周期。改用分差触发后每窗的触发开销约 179 周期。两份试验固件为 22,989、22,984 字节，可用栈分别为 19,296、19,304 字节。现用连续固件为 25,789 字节，可用栈 16,432 字节。新会议实板核对（board_temporal_comparison.csv） · 起点一板端词位（voice_20261221/board_words_1.json） · 起点二板端词位（voice_20261222/board_words_1.json）

## 10×10 和 12×12

从原 10×10 四区最大值加平均值的两个训练起点，各自训练 10×10 与 12×12 八轮。每组使用同一训练数据、镜像增强、学习率安排和量化校准；同一随机顺序、46,000 张训练图、2,048 张训练校准图、4,000 张验证图。起点一 12×12 从 2,436 提高到 2,489，改对 314、改错 261。起点二从 2,412 提高到 2,463，改对 319、改错 268。各类逐图变化和两组训练输出均保留。按类改对和改错（paired_validation.csv） · 10×10 训练（cifar10_train.txt） · 12×12 训练（cifar12_train.txt） · 入选 12×12 权重（image12_model）

12×12 单次推理约 99,730 周期，即 3.2911 ms。单次计算已超出当前 10×10 均衡档的 1.8651 ms 预算，正式配置选用 10×10。其首层、第二层及池化分类中位数为 30,776、56,174 和 12,394 周期。10×10 卷积优化后，按训练图和验证图重新选镜像分差，阈值仍为 10，验证集以估算的 53,861.4 周期认对 2,494 张。12×12 板内逐层（image12_layers.csv） · 预算与镜像阈值选择（image10_unroll_selection.csv）

冻结结果后，实板用官方测试和新的 CIFAR-10.2 比较入选的 12×12 单遍配置与 10×10 均衡档。官方测试 12×12 改对 724 张、改错 778 张，净少 54 张，退步最多的是马（−45）和卡车（−44）。CIFAR-10.2 改对 163 张、改错 170 张，净少 7 张，猫和马各净少 10 张。12×12 的平均板内时间两组均为 3.2911 ms，10×10 分别为 1.7842 和 1.8828 ms。两者的板内用时范围在现用预算下无法对齐，表中的改对和改错对应实际运行配置。逐类对照（image_dataset_changes.csv） · 官方 12×12 实板结果（image12_official.txt） · 独立图片 10×10（final_cifar102.txt） · 独立图片 12×12（image12_new.txt） · CIFAR-10.2 作者发布页（https://github.com/modestyachts/cifar-10.2）

## 第二层卷积

优化选中 10×10 的第二层。在配对图片中，板上单次输入写入和读回中位数分别约 0.215 ms 和 0.109 ms，原第二层独占约 0.615 ms，且高于首层。连续语音 ARM 提特征的总时长另行测量，时序分支按固定误触发上限选版。将处理 16 个输入通道的四次循环展开，沿用 `VMAC4S` 及同一权重。在 30.303 MHz 板上，24 个内置样本的第二层从 18,646 降到 17,194 周期，首层 14,320 与池化和分类 2,638 周期一致。另在 256 张固定图片上逐张提交，电脑请求中位数从 4.721 到 4.583 ms。图音交替中 10×10 图片的文件到结果中位数从 5.220 到 5.185 ms，第 95 百分位从 5.980 到 7.100 ms。逐层及文件等待时间对照（kernel_and_input.csv）

常驻固件由 21,000 增至 21,316 字节，可用栈从 21,548 变为 21,228 字节。沿用同一份 FPGA 配置，LUT、DSP、块 RAM 与时钟相同。计算已减少，交替输入的尾部等待在本次样本中增加。电路资源与时序（../../pynq_z2/resident_30mhz/timing_summary_routed.rpt）

## 正式版输入与重建

| 四档各跑同一万张 CIFAR-10 | 正确数 | 平均板内用时 |
|---|---:|---:|
| 8×8 快速（final_8_fast.txt） | 5,848 | 1.1054 ms |
| 8×8 均衡（final_8_balanced.txt） | 5,908 | 1.4218 ms |
| 10×10 标准（final_10_standard.txt） | 6,072 | 1.4064 ms |
| 10×10 均衡（final_10_balanced.txt） | 6,140 | 1.7842 ms |

逐图结果均与各自的电脑整数结果一致。图片、单条语音、图片依次返回 `deer → yes → deer`。单条语音复测认对 3,668 / 4,890 条，58,680 个分数一致。独立源码目录构建的五份固件逐字节一致，4,045,516 字节 FPGA 配置数据也相同。30.303 MHz 建立余量 1.961 ns，保持余量 0.046 ns。重建对照（rebuild_comparison.txt）

在同一连接依次提交 8、22.05、44.1 和 48 kHz 的四份双声道整数 PCM WAV。后两份长 60.373、120.373 秒，48 kHz 为 24 位。四份分别检查了 58、58、238、478 窗，板上分类与触发全部与电脑复算一致。2,329.181 秒原验收录音上传一次，板上处理 99.86 秒，ARM 特征计算 72.10 秒。9,313 窗的 111,756 个分数与所有触发决定复现，仍命中 68 / 192 个目标词（混噪 28 / 96），无目标段误触发 6 次，含目标词段额外触发 0 次。多份双声道 WAV（final_multifile.txt） · 长录音实板（final_long.txt） · 与旧版逐窗比较（long_replay_comparison.txt）

加载独立重建产物后，从解压目录的运行脚本连续提交鹿图、单条语音、鹿图以及三份双声道 WAV。前两份 44.1 和 48 kHz 的正例文件各有 29 窗，均在各自文件的 4,000 和 7,250 ms 触发。第三份 48 kHz、24 位的 120.373 秒原录音有 478 窗，重建前后的分数及触发决定完全一致。重建后普通入口（rebuilt_normal_entry.txt） · 连续两份文件对照（rebuilt_wav_compare.txt）

解压后构建 RISC-V 仿真器，66 个官方程序全部通过。自定义指令参考执行 386 项，编码核对 19 条，AutoTile 测试 29 项通过。官方指令测试（independent_riscv.txt） · 指令参考（independent_iss.txt） · 编码（independent_encodings.txt） · AutoTile（independent_autotile.txt）

## 重跑入口

以下命令从工程目录运行。新会议 WAV 从 AMI 官方目录下载，保留 `会议.麦克风.wav` 的文件名。将 `$ami` 指向此前七场 WAV 和官方手工标注压缩包，`$new` 指向四场新 WAV，`$earlier` 指向 IN1007 两路 WAV，`$work` 选一个本机输出目录。

```powershell
$Bundle = '03_实验与结果/results/bench/kws/continuous_noise_20261204'
$Trial = '03_实验与结果/results/bench/temporal_size_20261204'
python -B 02_验证与工具/tools/train_kws_temporal.py prepare --bundle $Bundle --original $ami --audio $new `
  --previous $earlier --out "$work/features" --split train development previous test
python -B 02_验证与工具/tools/train_kws_temporal.py fit --bundle $Bundle --cache "$work/features" --out "$work/voice"
python -B 02_验证与工具/tools/train_kws_temporal.py evaluate --bundle $Bundle --cache "$work/features" --out "$work/voice" --split test
& ./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -KwsEventsBundle "$Trial/voice_20261221" -OutputDirectory $work
```

仅编固件时，将工程包内 `03_实验与结果/results/pynq_z2/resident_30mhz` 的 `epv32_pynq.bit` 和 `epv32_pynq.hwh` 放入输出目录的 `shared`。测试语音分支时，运行入口同时指定 `-OverlayDirectory "$work/shared"`、`-SpeechBundle "$Trial/voice_20261221"` 和设备端 WAV 参数。

12×12 从 `-ImageHighBundle "$Trial/image12_model"` 构建。用 `02_验证与工具/tools/eval_cifar_flip.py --firmware single --board --shared --verify --model-dir "$Trial/image12_model"` 处理相应输入。两组配对训练通过 `02_验证与工具/tools/train_cifar_quadrants.py --include-mean --epochs 8 --modes joint --size 10` 与 `--size 12`，两次均用 `--initial "$Trial/training_starts/init1.pt" "$Trial/training_starts/init2.pt"`。卷积对照的原循环用 `-UnrollWideConv2:$false` 构建。CIFAR-10.2 从作者的 `cifar102_test.npz` 取 `images` 和 `labels`，分别用 `numpy.save` 写成同目录的 `cifar10.2_data.npy` 和 `cifar10.2_labels.npy`，传图像数组给图像测试入口。


连续提交两份录音的入口如下。两次输出分别使用 `windows_1.txt` 和 `windows_2.txt`。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -SpeechReplay @($wav44, $wav48) -SpeechEvents -OnDevice `
  -VerifyDevice -Capture ./windows.txt
```
