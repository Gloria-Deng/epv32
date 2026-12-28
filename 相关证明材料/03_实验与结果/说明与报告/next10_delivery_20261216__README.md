# 20 VRF 后续十天交付记录

**当前采用的道路统计为 311 个未选中、13 个选中分错、9 个选中分对。** 原研究使用了整幅照片宽高来解释中央方形坐标，下文逐日记录保留当时结果。更正后的数据及实板复测（ACCEPTANCE.md）

本目录保存两条研发线共用的实板对照程序、正式版复查结果和最终独立解压验收。逐日开发记录见芯片线（../conv1_12_vrf20_next/README.md）与道路线（../road333_attribution/README.md）。

## 已完成复查

### 第 1 天正式版固件与 333 个固定输入

芯片线从源码重建 12×12 正式固件，shared 下 image.bin、image10.bin、resident.bin、kws.bin、kws_events.bin 与 03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz 对应文件逐字节一致。image10.bin 为 36,216 B，resident.bin 为 23,056 B，可用栈 18,468 B。

lead 在同一 PYNQ-Z2 上以正式入口复跑 333 个固定车辆输入，FCLK0=30.303 MHz。正确 13/333，汽车 4/187，卡车 9/146，整图平均 39,784.32 周期，P95 39,787。与 independent_recheck.zip 的 vehicle.csv 逐图比较 38 项，零差异；conv1、conv2、pool+FC 和整图周期也逐行相同。

原始逐车输出随包保存在 original_2x3_333.csv（original_2x3_333.csv），详细比较见 day1_compare_333.json（day1_compare_333.json）。

### 正式版 23,645 张预备对照

同一块板、同一正式 12×12 固件复跑八来源 23,645 张，正确 12,863，平均 39,784.58 周期，P95 39,789。与独立验收归档逐图比较 38 项，零差异，所有周期逐行相同。原始输出为 E:/codexproject/epv32_20vrf_next10/day1_original_23645.csv，比较见 day1_compare_23645.json（day1_compare_23645.json）。

### 第 9 天 10×10 正式入口复查

同一块板以 `-HighResolution -Balanced` 和 `03_实验与结果/results/pynq_z2/image10_conv1_4x4_30mhz` 运行五来源 21,469 张。正确 11,788，整图平均 35,245.23 周期，P95 45,052；与独立验收归档逐图比较 38 项，零差异，conv1、conv2、pool+FC 和整图周期逐行相同。原始输出为 E:/codexproject/epv32_20vrf_next10/day9_original_21469.csv，比较见 day9_compare_21469.json（day9_compare_21469.json）。

### 第 9 天连续语音复查

正式 `official` 配置通过 `-OnDevice -VerifyDevice` 处理 38 分 49 秒录音。板端 9,313 窗、74 次触发，111,756 个类别分数和 9,313 个触发决定与电脑整数参考一致。原始输出见 day9_original_speech.txt（day9_original_speech.txt）。

### 道路定位首层分解（原研究的整图换算）

241 帧各运行一次正式 YOLOX，旧规则和几何匹配均复得 MIO 15/108、夜间 5/225，与历史逐车零差异。333 个目标中的 313 个未选中目标可互斥拆为：290 个没有 IoU 达到 0.50 的合适候选，15 个有合适候选但正式入口回到整图，8 个有合适候选但选了另一框；其余 20 个选中本车。按来源，MIO 为 15/78/9/6，夜间为 5/212/6/2。只改选框次序最多可能挽回 6 个目标。241 帧中有 92 帧各含两辆车，每帧单框至少使 92 个目标无法同时被覆盖；这与上述定位错误存在重叠，不能直接相加。

原始逐目标结果为 day3_targets.csv（../road333_attribution/day3_targets.csv），逐帧结果为 day3_frames.csv（../road333_attribution/day3_frames.csv），汇总为 day3_summary.json（../road333_attribution/day3_summary.json）。

### 第 4 至 6 天候选固定输入实板

5×2 与 5×3 都通过 45 个输入的朴素整数卷积检查，每个输入 1,600 个首层字节和最终 10 分数零差异。5×2 在 333 个固定输入上 38 项零差异，首层 13,544 周期，整图平均 37,023.32、P95 37,026。5×3 同样 38 项零差异，首层 13,124 周期，整图平均 36,603.32、P95 36,606；相对正式版省 3,181 周期（8.00%），相对 5×2 再省 420 周期。5×3 图像固件 37,096 B，常驻固件 23,936 B，可用栈 17,588 B。比较见 day4_5x2_compare_333.json（day4_5x2_compare_333.json） 和 day6_5x3_compare_333.json（day6_5x3_compare_333.json）。

### 第 8 天 5×3 全量实板与采纳决定

同一块 PYNQ-Z2、30.303 MHz 下，5×3 在 23,645 张八来源图片上仍为 12,863 正确，逐图 38 项零差异。首层 16,305→13,124 周期，整图平均 39,784.58→36,603.58，P95 39,789→36,608；全部 23,645 张均省 3,181 周期，无一张退步。333 个固定车辆输入仍为 13 正确，平均 36,603.32、P95 36,606。5×3 图像固件 37,096 B，常驻固件 23,936 B，可用栈 17,588 B；位流与正式版相同。比较见 day8_5x3_compare_23645.json（day8_5x3_compare_23645.json） 和 day6_5x3_compare_333.json（day6_5x3_compare_333.json）。

采纳 5×3 为 12×12 默认首层。正常构建的 12×12 五程序与显式 `-Conv1WideTile 5x3` 逐字节一致；10×10 正常构建与正式版五程序逐字节一致，见 day9_default_build_compare.json（day9_default_build_compare.json）。`-Conv1WideTile off` 可恢复旧 2×3 首层，五程序与原正式版逐字节一致，见 day9_legacy_restore_compare.json（day9_legacy_restore_compare.json）。

### 第 9 天道路人工框与自动视图板端核对

使用正式 12×12 固件直接发送已保存的 12×12×3 INT8，不再次缩小或量化。333 个人工框视图的 3,330 个分数和 333 个预测全部与电脑一致；241 个自动视图的 2,410 个分数和 241 个预测全部与电脑一致。两类输入的首层均为 16,305 周期。原始摘要见 day9_manual_333_formal.json（day9_manual_333_formal.json） 和 day9_auto_241_formal.json（day9_auto_241_formal.json）。改用采纳的 5×3 固件后，两类输入仍全部分数与预测一致，首层均为 13,124 周期，见 day9_manual_333_5x3.json（day9_manual_333_5x3.json） 和 day9_auto_241_5x3.json（day9_auto_241_5x3.json）。第 7 天三张表可由这些板端分数直接重算，结果不变。

### 第 9 天正常道路入口与芯片自检

选取 7 个有实例的夜间目标，覆盖两者都对、仅人工框对、选中后分错、有候选但回整图、有候选但选另一框、无合适候选，以及一次自动定位。正式 `-RoadFraming Aerial` 与 `-RoadBox` 路径的 70 个分数和 7 个预测全部与批量 INT8 参考一致，见 day9_normal_entry_compare.json（day9_normal_entry_compare.json）。

芯片自检通过：AutoTile 40/40；EPV 普通与 20 寄存器专用自检 fails=0；指令模拟器 7/7 程序的寄存器、存储、EPV、陷入和总线写全部一致；20 条编码三方一致；rv32ui 42/42、rv32um 8/8、rv32mi 16/16；EPV 开与关两档 RTL lint 均返回 0。原始输出见 day9_chip_checks.txt（day9_chip_checks.txt） 和 day9_lint.txt（day9_lint.txt）。

### 第 10 天独立解压验收

以下是送验版的记录。最新交付另见独立工程验收（ACCEPTANCE.md）。独立解压到 E:/codexproject/epv32_20vrf_next10/day10_unpack 后，从正常构建入口重建 10×10 与 12×12 两档，共十份固件；与包内 image10_conv1_4x4_30mhz 和 image_night12_conv1_5x3_30mhz 逐字节全部一致，见 day10_ten_programs.json（day10_ten_programs.json）。送验包的历史表 road333_answers.csv 按当时的整图宽高换算复算为 333 行、241 帧，表一 313/12/8、表二 5/15/23/290、表三 8/20/7/298，见送验时的复算（day10_final_road_recount.json）。当前 原图像素口径的复算（day10_road_recount.json）。正常入口的图片与人工框原图运行记录见本目录 day10_unpack_image.txt 和 day10_unpack_road.txt。

最终采用决定与下一步见 DECISION.md（DECISION.md）。

## 共用命令

```powershell
$work = 'E:/codexproject/epv32_20vrf_next10'
$cred = (Resolve-Path '../04_本机运行/本机配置/board-ssh.xml').Path
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz -ImageModelDirectory 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -ImageTestPath E:/codexproject/epv32_diverse_truck_sources_20261205/diverse_holdout_combined.npz -ImageResults "$work/day1_original_333.csv" -CredentialPath $cred
python -B 03_实验与结果/results/bench/next10_delivery_20261216/compare_board_runs.py --reference "$work/day1_reference/vehicle.csv" --candidate "$work/day1_original_333.csv" --out 03_实验与结果/results/bench/next10_delivery_20261216/day1_compare_333.json
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -OverlayDirectory 03_实验与结果/results/pynq_z2/image10_conv1_4x4_30mhz -ImageModelDirectory 03_实验与结果/results/bench/cifar10x10_20261204 -ImageTestPath E:/codexproject/epv32_image_20261205/all_test_sets.npz -ImageResults "$work/day9_original_21469.csv" -CredentialPath $cred
./02_验证与工具/tools/run_shared_inference.ps1 -SpeechProfile official -SpeechReplay E:/codexproject/epv32_speech_events/test/continuous.wav -OnDevice -VerifyDevice -OverlayDirectory 03_实验与结果/results/pynq_z2/image10_conv1_4x4_30mhz -CredentialPath $cred
./03_实验与结果/results/bench/next10_delivery_20261216/run_exact_int8.ps1 -InputNpz 03_实验与结果/results/bench/road333_attribution/manual_views.npz -Output "$work/day9_manual_333_formal.csv" -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz -CredentialPath $cred
./03_实验与结果/results/bench/next10_delivery_20261216/run_exact_int8.ps1 -InputNpz 03_实验与结果/results/bench/road333_attribution/auto_views.npz -Output "$work/day9_auto_241_formal.csv" -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz -CredentialPath $cred
```

`compare_board_runs.py` 比较 38 项分数与决定，并分别统计 conv1、conv2、pool+FC 和整图的均值、P95、逐行改善与退步。`run_exact_int8.py` 用于第 9 天道路板端复核，直接发送已保存的 12×12×3 INT8，不再次缩小或量化。
