# 《端侧神经网络加速芯片》推理与输入验收

正式图像权重和连续语音权重沿用上一工程版。默认 10×10 均衡档以 30.303 MHz 跑完 CIFAR-10，一万张认对 6,140 张，平均板内 1.7842 ms。单条语音的 4,890 段录音认对 3,668 段，58,680 个分数全部与独立计算相符。四档图像和单条语音共用一份常驻程序。在一条命令里连续提交图片、短语音、长录音和带标签的整批图像，现在只连接和配置一次 PYNQ-Z2。本版短语音及一万张图实测（default_official.txt） · 四档图像（../temporal_size_20261204/README.md） · 正式固件的片上内存（../../pynq_z2/resident_30mhz/resident_memory.txt）

## 同一次连接处理不同输入

旧入口先启动图片和语音程序，再启动第二个程序重连板卡、重新传输 FPGA 电路处理整批图片。现在两类请求交给同一个程序。已有图片之后，批量结果接着前一张图片编号。切换程序后，从对应程序的起始编号计数。每张图的首遍和最终十个整数分数、复算决定和返回编号都与对应参考核对。推理入口（../../../../02_验证与工具/tools/run_shared_inference.py） · 图像读取与比较（../../../../02_验证与工具/tools/eval_cifar_flip.py）

在同一台电脑和同一块板上，依次提交鹿图、一条 `yes`、同一张鹿图，再提交同一批 32 张图片。两个版本各测三次，顺序为旧、新、新、旧、旧、新。包含本地程序启动、连接、传输、板内计算和结果写盘的总用时中位数从 **40.77 秒降到 21.30 秒**。前三次输入都返回 `deer → yes → deer`，整批都认对 18 张，每张图的分类分数和芯片周期一致。此处测的是一次完整命令的等待时间。六次测量（session_times.csv）

图像入口可直接读取 CIFAR-10 的 Parquet、CIFAR-10.1 的成对 NPY，以及作者发布的 CIFAR-10.2 压缩包 `cifar102_test.npz`。保留作者图像顺序和标签。用这份原包在混合输入后复测，正式配置仍认对 **984 / 2,000**，平均板内 1.8828 ms，实际复算 1,254 张。与旧入口先拆出两个数组的结果相比，全部图片的 44 项确定性输出逐项一致。板上逐图结果（cifar102.csv） · 完整命令输出（files_and_cifar102.txt） · 作者发布页（https://github.com/modestyachts/cifar-10.2）

## 常见录音格式

Windows 软件录出的扩展整数 PCM WAV 现可直接用于单文件识别、连续识别和训练。板上对比了 48 kHz 双声道、32 位容器承载 24 位有效数据的扩展 WAV 与对应的普通 PCM。两份各有 14 窗，168 个分数逐个一致，均在各自文件的 **2,500 和 4,000 ms** 触发。两份录音分别提交时触发状态重新开始。电脑另测 5 种位宽和声道组合。每一种重采样后的 70,281 个值都与同内容的普通 PCM 一致。随包扩展 WAV（../pcm_ext_20261204/yes_ext_24in32_stereo_48k.wav） · 板上扩展 WAV（extended_pcm_windows.txt） · 普通 PCM 对照（ordinary_pcm_windows.txt） · 全部格式测试（../pcm_ext_20261204/README.md）

## 同一遍数的两种图像配置

默认配置在首遍最高分与第二名相差至多 10 分时，用同一模型计算水平镜像图。研究配置保留原始首遍和相同触发条件，仅将第二遍换成经过教师模型指导的另一组 10×10 权重。芯片共用卷积单元、四区分类和中间缓冲，按训练校准得出的比例 119186 / 65536 把镜像分数换回首遍单位，再求和并选出得分最高的类别。运行时两组权重都在片上，无需为每幅难图重新装载程序。镜像权重与校准（../image_learning_20261204/README.md） · 芯片计算（../../../../01_设计源码/sw/bench/board_demo.c）

两种配置逐张比较了 14,000 张真实测试图。每张图的首遍十个分数、镜像决定和复算次数完全相同。研究配置的芯片类别及最终十个分数与独立整数计算逐张一致。

| 数据来源 | 默认正确数 | 双权重正确数 | 改对 / 改错 | 两版复算次数 | 平均板内用时，默认 → 双权重 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 官方（10,000 张） | 6,140 | **6,235** | 605 / 510 | 5,437 | 1.7842 → **1.7774 ms** |
| CIFAR-10.1 v6（2,000 张） | 966 | **980** | 127 / 113 | 1,259 | 1.8857 → **1.8784 ms** |
| CIFAR-10.2（2,000 张） | **984** | 963 | 107 / 128 | 1,254 | 1.8828 → **1.8755 ms** |

在 CIFAR-10.2 上，卡车改对 3 张、改错 21 张，净少 18 张，其中 11 张被改判为汽车。官方集的卡车反而净多 16 张。三套图片均已用于模型比较。本工程保留默认权重和可单独运行的研究配置，新来源图片将用于决定今后的取舍。三个来源逐类实板对照（board_image_comparison.csv） · 官方集板上测量（paired_official.txt） · CIFAR-10.1 板上测量（paired_101.txt） · CIFAR-10.2 板上测量（paired_102.txt）

芯片常驻固件由 21,316 增至 **26,176 字节**，其中第二组模型参数占 4,496 字节。可用栈由 21,228 变为 **16,372 字节**。两种配置使用同一 FPGA 电路。备用的独立高分辨率程序可用栈为 3,060 字节。标准档、单遍、8×8、普通语音和切换模式均有对照，独立高分辨率固件通过全部 24 个内置样本逐层诊断。常驻片上空间（../../pynq_z2/image_replay_30mhz/resident_memory.txt） · 电路仿真与固件切换（paired_rtl.txt）

## 自然会话

正式连续语音模型实板处理 ES2004b 和 TS3009b 的完整耳麦及桌面阵列录音，共 38,430 窗、461,160 个分类分数。所有分数与触发决定均与电脑整数计算相符，逐词匹配结果也相同。ES2004b 的 20 个 `yes` 两路都漏掉，TS3009b 的 45 个各检出 2 个。两场合计每路都是 **2 / 65**，耳麦误触发 6 次，阵列误触发 3 次。两路录的是同一批词，每路约 1.318 小时无目标语音。逐场实板汇总（meeting_totals.csv） · 板上运行结果（new_meetings.txt） · 耳麦逐词（meeting_words_3.json） · 阵列逐词（meeting_words_4.json）

这次按 AMI 词位训练可学习的时间分支，同时更新原声学模型的五个卷积层。四场训练会议含 255 个独立目标词，两路合计取了 842 个正窗和 26,466 个负窗。开发时把误触发限在现用模型同一批录音的水平，再测八位未参与过选参的说话人。在两场留出会议上，开发入选的权重在电脑整数计算中两路都为 **0 / 65**，误触发分别为 8 和 5 次。第二个起点为 2 / 65 和 1 / 65，误触发分别为 18 和 7 次。工程继续使用已上板的现用模型。训练、开发选择和留出结果（../aligned_speech_20261204/README.md）

## 电路与固件重建

从单独的解压目录构建电路。FPGA 配置从同步字起的 4,045,516 字节与正式版一致。30.303 MHz 时建立余量 1.961 ns，保持余量 0.046 ns，使用 12,859 个 LUT、4,079 个寄存器、13 个块 RAM 和 20 个 DSP。默认及双权重配置各重新编出五份固件，与随包对应文件逐字节一致。处理器的 66 个官方指令程序、自定义指令 386 项参考检查、19 种编码核对及 29 项 AutoTile 测试通过。重建、资源和指令测试（rebuild.txt）

## 从交付包运行

以下命令在解压后的目录中执行。`$data` 指向作者发布的 `cifar102_test.npz`。可用 `-CredentialPath` 指向已有的板卡登录文件。

```powershell
$picture = 'demo/pynq_z2/deer_test26.png'
$short = '03_实验与结果/results/bench/kws/samples/wavs/yes/004ae714_nohash_0.wav'
$audio = '03_实验与结果/results/bench/pcm_ext_20261204/yes_ext_24in32_stereo_48k.wav'
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath @($picture, $short, $picture) `
  -SpeechReplay $audio -SpeechEvents -OnDevice -VerifyDevice `
  -ImageTestPath $data -ImageResults ./cifar102.csv
```

试用已经编好的双权重配置时，保留 10×10 均衡档，并指定其目录。

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image_replay_30mhz `
  -ImageTestPath $data -ImageResults ./paired_images.csv
```

常规工程使用 `02_验证与工具/tools/build_shared_inference.ps1` 重新生成电路与固件。双权重构建另加 `-ImageReplayBundle 03_实验与结果/results/bench/image_learning_20261204/candidate`，两种构建可使用不同的 `-OutputDirectory`。只编译五份固件可加 `-PrepareOnly`。更换任意一组权重后，用两组模型重新计算校准比例，再通过 `-ImageReplayCalibration` 指定校准文件。运行自训第二模型时可用 `-ImageReplayModelDirectory` 指向相应的整数参考权重。构建入口（../../../../02_验证与工具/tools/build_shared_inference.ps1） · 分类训练与逐词结果（../aligned_speech_20261204/README.md） · 图像训练与逐图比较（../image_learning_20261204/README.md）
