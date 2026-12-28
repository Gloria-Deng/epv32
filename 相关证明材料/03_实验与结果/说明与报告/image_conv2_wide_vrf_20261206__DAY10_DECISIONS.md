# 端侧神经网络加速芯片　12 月 6 日工程验收

**采用加宽卷积内核。正式 10×10 均衡档与 12×12 单遍档均在 PYNQ-Z2 上重新逐图运行。车型分类头继续留在开发工具中，普通十类沿用默认镜像权重。** 交付文件名为 `端侧神经网络加速芯片_高校赛道_卷积提速复核版_20261206.zip`。

## 芯片性能与正确性

实板时钟为 30.303 MHz。扩充 8 个 128 位向量寄存器使 4×3 的十二个累加器可以跨权重加载复用。10×10 第二层每遍读取权重指令从 864 次降到 432 次。芯片每张图的周期包含固件实际执行的推理遍数。

| 使用方式 | 样本次数 | 提速前后正确数 | 平均周期，前 → 后 | P95 周期，前 → 后 | 第二层每遍周期，前 → 后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10×10 均衡，五来源 | 21,469 | 11,788 → 11,788 | 52,373.22 → 46,844.19（−10.56%） | 66,774 → 59,762 | 15,405 → 11,863（−23.0%） |
| 12×12 单遍，八来源 | 23,645 | 12,863 → 12,863 | 48,282.58 → 42,274.58（−12.44%） | 48,287 → 42,279 | 27,725 → 21,717（−21.7%） |
| 12×12 单遍，另测车辆裁剪 | 333 | 13 → 13 | 48,282.32 → 42,274.32 | 48,285 → 42,277 | 27,725 → 21,717 |

每个请求核对 38 项，包括图号、标签、推理遍数、镜像决定和三组十类分数。三组均零差异。两组主要测试的六项芯片周期也逐图复现了原采纳版的实板结果。官方 CIFAR-10 子集认对 6,140/10,000，平均周期从 51,239.14 降到 45,826.93。[本次上板逐图输出](board_recheck_details.zip) · [分组复测汇总](recheck_counts.csv) · [五来源明细](board_batch_default.csv) · [八来源明细](board_batch_night12.csv) · [车辆 333 次明细](board_vehicle333.csv)

五来源为 CIFAR-10、CIFAR-10.1、CIFAR-10.2、STL-10 和 COCO。八来源另含 Open Images 的测试及验证部分和 CINIC-10 的 ImageNet 部分，两大批有重合。固定相机、夜间车辆的 333 个已知目标裁剪来自 MIO-TCD 108 个和 TrafficNight 225 个，单独补测，汽车认对 4/187，卡车 9/146。这一组沿用了既有照片。上述 45,114 是两个配置的推理次数。

采用配置在原 Vivado 布局布线报告中使用 13,314 LUT、5,110 个寄存器、13 块 BRAM 和 20 个 DSP，相对原设计增加 729 LUT 与 1,032 个寄存器。建立余量 +1.118 ns，保持余量 +0.074 ns。随包固件对应的 RTL 自检、66 项 RISC-V 指令测试、391 项指令模拟器检查、20 项编码一致性检查和 29 项 AutoTile 测试通过。[布局资源](../../pynq_z2/image10_wide_vrf_30mhz/utilization_placed.rpt) · [布线时序](../../pynq_z2/image10_wide_vrf_30mhz/timing_summary_routed.rpt)

## 车型与镜像的采用决定

- **车型头暂缓接入。** 训练与已知框入口的 212 个夜间输入已逐项对齐。正式自动航拍入口在 285 帧、407 个标注框上只有 80 帧使用检测框，135 帧没有候选，70 帧分数过低。第 4 天按实际入口复算，车型判断在留出 241 帧中接手 26 帧、认对 11 帧，其余 215 帧由普通十类认对 3 帧。从原交付包重新执行第 3 天取景和训练对照，60 行结果与提交表相同。六组改动均未同时保住固定相机和夜间卡车。[取景一致性](../image_night_truck_diagnosis_20261205/README.md) · [定位分组](../image_vehicle_eval_groups_20261205/README.md) · [车型判断结果](../image_vehicle_selective_20261206/README.md)
- **普通十类保留默认镜像。** 修正只执行首遍的图片被计作复算的问题。在 10,734 张留出图上，选择器和默认均做了 6,161 次镜像，选择器认对 6,024，默认 5,956。选择器多认对 68 张，但 CIFAR-10.2 少 7 张、猫少 9 张。按事先约定保住各来源和重点类别的条件选参数，最终选回默认规则。[镜像选择对照](../image_day6_mirror_selection_20261206/README.md)

## 正常入口和重建

原采纳包只传 `-HighResolution -Balanced` 会选用上一版配置，鹿图为 32,732 周期。复核版通过相同命令进入新配置，鹿图为 `deer`、29,226 周期。12×12 批量入口会按所选硬件目录读取 `vehicle_selected` 配套权重。两档独立重建后的五份程序均逐字节等于对应包内程序。仅提供普通照片且不指定高分辨率时，入口为 8×8 常规档。

从解压目录运行。将 `$cred` 设为本机已有的 `board-ssh.xml` 路径。两种分辨率可共用工程目录，分别写入各自的编译输出。

```powershell
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath demo/pynq_z2/deer_test26.png -CredentialPath $cred
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_wide_vrf_30mhz -ImageTestPath E:/codexproject/epv32_diverse_truck_sources_20261205/diverse_holdout_combined.npz -ImageResults E:/codexproject/epv32_vehicle333_check.csv -CredentialPath $cred
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory E:/codexproject/epv32_rebuild10
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -OutputDirectory E:/codexproject/epv32_rebuild12
python -B 03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/day8_batch_compare.py
python -B 03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/day8_batch12_compare.py
```

两个逐图对照命令只使用随包结果。重新上板运行整批时，10×10 的输入是 `E:/codexproject/epv32_image_20261205/all_test_sets.npz`，12×12 为 `E:/codexproject/epv32_cifar102_adaptation/all_sources.npz`。分别用相应档位加 `-ImageTestPath` 与 `-ImageResults`，随后用对照命令的 `--candidate` 指向新生成的文件。

普通鹿图、已知框、自动取景的稳定单请求中位数分别为 6.05、47.24、60.25 ms。38 分 49 秒的连续语音在新位流上完成 9,313 窗，74 次触发，111,756 个类别分数和全部窗口触发决定与电脑参考相同。[各入口耗时与连续语音](../image_day9_entry_timing_20261206/README.md)

## 下一项研发

优先补独立拍摄日期和机位的夜间车辆照片，同时人工标出无车画面、车辆位置和类别。分开统计定位命中、给定真框的车型正确数、自动取景最终正确数。三项计数可以区分损失来自找车、辨认车型还是交回通用档。现有 MIO 划分只有照片编号。
