# 八来源大样本周期与请求耗时

## 同一输入的新旧对照

输入为冻结的 `all_sources.npz`，23,645 张 32×32 RGB 图，顺序与历史 `board_23645.csv` 逐图一致。新夜间常驻使用 12×12、单遍、`adaptive=False`，每批 32 张。23,645 个最终十分数与旧归档逐项相同，正确数仍为 12,863。

| 指标 | 旧版权重缓冲前 | 新版权重缓冲常驻 | 变化 |
|---|---:|---:|---:|
| conv2 周期 | 19,135 | 17,407 | −1,728 |
| 整图平均周期 | 36,511.579 | 34,783.579 | −1,728 |
| 整图中位周期 | 36,512 | 34,784 | −1,728 |
| 整图 P95 周期 | 36,516 | 34,788 | −1,728 |
| 正确数 | 12,863/23,645 | 12,863/23,645 | 0 |

整图平均减少 4.73%。另取 64 张分布在同一输入中的图片，旧夜间独立与新夜间独立按 32 张一组交替运行，每张正好少 1,728 周期，十分数差异为 0。逐来源结果见 03_实验与结果/results/summary.json（03_实验与结果/results/summary.json），完整逐图输出见 03_实验与结果/results/full_new_resident.csv（03_实验与结果/results/full_new_resident.csv）。

第 13 天 PYNQ-Z2 的 27 次对照使用同一份 37,100 B 固件和同一个输入。换到有 36 项只读权重缓冲的位流后，第二层由 19,123 降至 17,395 周期，整图由 36,504 降至 34,776 周期，十分数逐项相同。仿真中，第二层 576 次权重向量读取有 432 次命中，每次由 6 降至 2 周期，其余 144 次仍为 6 周期，合计少 1,728 周期。常驻固件把权重放到硬件认可的只读范围，使相同硬件可在常驻入口复用权重。第 13 天逐次实板返回（../../day13_board_validation/board_runs.csv） · 命中与周期仿真（../../day12_conv2_weight_buffer/README.md） · 常驻布局（../../day14_resident_weight_buffer/README.md）

## 耗时判断

12 张 NAT 原图的连续单框测量中，新夜间常驻整请求中位 23.966 ms、P95 27.162 ms；电脑准备中位 19.419 ms，其中定位 10.208 ms；板端请求中位 4.350 ms；芯片计算中位 1.148 ms。current12 每次省 1,728 周期，在 30.303 MHz 下约 57.0 微秒，只占整请求很小一部分。

因此下一项芯片工作不由 8×8 的 1,152 次未命中直接驱动。先复用同一连接的图像解码、定位和裁剪结果，再测多框连续提交；若之后卷积仍占主要时间，再分析 8×8 权重读取顺序。局部搜索在 12 帧上额外增加 20 次定位前向、约 882 ms 主机耗时，新增认对为 0，暂不接入正式入口。

## 复跑

从解压包根目录执行。八来源周期专项读取外部冻结数组。普通文件整请求计时包含电脑准备、提交和等待，可直接使用随包逐请求记录复算。普通文件计时与原始记录（../ordinary_file_timing_20261210/覆盖计时与道路诊断.md）

```powershell
$workspace = 'D:/Desktop/全国RISC-V高水平创新及应用大赛-高校赛道'
$data = Join-Path $workspace '03_开发复现/当前复现输入'
$credential = Join-Path $workspace '04_本机运行/本机配置/board-ssh.xml'
$out = Join-Path 'E:/codexproject' ('rv_eight_sources_' + [guid]::NewGuid().ToString('N'))
./03_实验与结果/results/bench/night_road_next10/day15_release/timing/run_eight_sources.ps1 `
  -Data "$data/epv32_cifar102_adaptation/all_sources.npz" `
  -CredentialPath $credential -OutputDirectory $out -PairedSamples 64 -BatchSize 32
```

原始数组由工作区的复现数据目录提供。脚本核对八来源图片顺序、历史标签和逐图分数。
