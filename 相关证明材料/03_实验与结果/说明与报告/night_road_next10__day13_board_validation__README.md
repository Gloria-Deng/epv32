# 第13天：36项权重缓冲候选位流板端验证

## 结论

候选位流在 PYNQ-Z2 上与正式位流使用同一份 37,100 B current12 固件、同一份 image12 输入完成对照。正式实测 conv2 19,123 周期、整图 36,504 周期；候选实测 conv2 17,395 周期、整图 34,776 周期。conv2 和整图均减少 1,728 周期，十个分数逐项相同。

候选连续运行 12 次，并在位流重载、3 次 image/image10 固件切换、第二次位流重载、正式位流回切后再次重载候选时，分数和周期全部保持不变。27 次正式及候选推理无板端错误。建议采纳候选进入正式集成；本轮没有替换生产 RTL、正式位流或正式固件。

## 输入与构建边界

- 输入文件为 inputs/image12.mem（inputs/image12.mem），108 个十六进制字，SHA-256 `a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a`。
- 板端实际按小端字序上传 432 B，SHA-256 `abf1a8e836360d5541ebe11652553a7747fe586fab00fed377861a658971a27f`。没有使用固件内置第12张图代替。
- 固件为 firmware/current12_image10.bin（firmware/current12_image10.bin），37,100 B，SHA-256 `153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b`，与正式归档 image10.bin 逐字节相同。
- 候选 RTL 来自第12天 `research_rtl`，其中 `epv32_wbuf36.v` SHA-256 `b191357f8085ff89dd1d45e7e8c124c6f7681aacb6aaa62da1109bf429e4a39e`。
- 最终候选位流为 bitstream/epv32_pynq.bit（bitstream/epv32_pynq.bit），4,045,773 B，SHA-256 `3f58d57eb6e11dfed01fde46a89d85c6b5e08044aa27d20aa63727744f11dd11`；配套 bitstream/epv32_pynq.hwh（bitstream/epv32_pynq.hwh） SHA-256 `68bbcdeca76ecdb1d7f4904090cd6be6253a0ecb0356c5ba2966bd0cf08cdf42`。
- 正式对照位流保留在 `03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz/epv32_pynq.bit`，4,045,773 B，SHA-256 `96a7433f5a9d0c145b27052a081723a4d3cc30eb51496918a8471eaaee3466a5`，本轮没有修改。
- Vivado 2026.1 工程和中间文件位于 `E:/codexproject/day13_board_work/vivado_candidate`，板端暂存目录位于 `E:/codexproject/day13_board_work/overlays/formal` 和 `E:/codexproject/day13_board_work/overlays/candidate`。

首次按第12天脚本的 `cifar-adaptive` 配置构建时，位流可以加载，但板端 worker 返回 `Expected an overlay that supports firmware switching`。正式归档位流实际使用 `shared` 配置。最终候选已改用与正式位流相同的 `shared` 配置重建，并重新完成全部板端项目。首次构建和错误原始记录保存在 initial_cifar_adaptive_build.json（initial_cifar_adaptive_build.json）、initial_cifar_adaptive_board_errors.json（initial_cifar_adaptive_board_errors.json）、initial_cifar_adaptive_board.log（initial_cifar_adaptive_board.log） 和 initial_cifar_adaptive_raw_receipts.jsonl（initial_cifar_adaptive_raw_receipts.jsonl）。

## 位流资源与时钟

正式列为当前正式归档报告，候选列为第13天最终 shared 构建报告。两者均为 `xc7z020clg400-1`、30.303 MHz 请求时钟、33.000 ns 约束。

| 指标 | 正式归档 | 第13天候选 | 候选减正式 |
|---|---:|---:|---:|
| Slice LUT | 14,260 | 14,752 | +492 |
| Slice FF | 5,626 | 5,699 | +73 |
| 用作分布式 RAM 的 LUT | 88 | 260 | +172 |
| BRAM tile | 13 | 13 | 0 |
| WNS | +1.800 ns | +0.967 ns | -0.833 ns |
| WHS | +0.027 ns | +0.040 ns | +0.013 ns |
| 由 WNS 折算 Fmax | 32.051 MHz | 31.218 MHz | -0.833 MHz |

候选满足原 33 ns 建立和保持约束。第12天 README 中的 14,699 LUT、5,696 FF、WNS +1.046 ns 是 `cifar-adaptive` 配置的结果，不能直接当作本次 shared 正式对照配置的资源数。

机器可读结果见 resource_summary.json（resource_summary.json） 和 resource_comparison.csv（resource_comparison.csv），原始报告见 vivado/utilization_placed.rpt（vivado/utilization_placed.rpt） 和 vivado/timing_summary_routed.rpt（vivado/timing_summary_routed.rpt）。

## 板端方法

板卡为 192.168.2.99，SSH 登录成功后由保存的凭据启动 PYNQ worker。凭据从 `04_本机运行/本机配置/board-ssh.xml` 读取，命令和日志没有打印密码。

两臂均使用正式 normal shared 入口，`prefer_resident=False`，明确加载 37,100 B image10 固件。输入通过 image10 自适应协议上传，每项 `inference_count=1`、`mirror_cycles=0`，因此首遍分数和最终分数相同。板端时钟均为 30.30303 MHz。

板端 JSON 中 `autotile_cycles` 是 conv1、conv2、pool+FC 三段之和，正式为 36,093，候选为 34,365。用户要求的整图周期使用固件协议返回的 `image_cycles`，正式为 36,504，候选为 34,776。两者在 CSV 中分别保存为 `layer_sum_cycles` 和 `cycles`，没有混用。

## 板端结果

| 阶段 | 次数 | conv1 | conv2 | pool+FC | 整图 | 十分数差异 |
|---|---:|---:|---:|---:|---:|---:|
| 正式首次加载 | 3 | 13,123 | 19,123 | 3,847 | 36,504 | 0 |
| 候选首次加载 | 12 | 13,123 | 17,395 | 3,847 | 34,776 | 0 |
| 候选位流重载后 | 3 | 13,123 | 17,395 | 3,847 | 34,776 | 0 |
| 候选3次固件切换后 | 3 | 13,123 | 17,395 | 3,847 | 34,776 | 0 |
| 候选第二次位流重载后 | 3 | 13,123 | 17,395 | 3,847 | 34,776 | 0 |
| 正式位流回切 | 1 | 13,123 | 19,123 | 3,847 | 36,504 | 0 |
| 候选最终重载 | 2 | 13,123 | 17,395 | 3,847 | 34,776 | 0 |

正式实测周期与归档 19,123 / 36,504 一致，因此本轮同时核对候选绝对值 17,395 / 34,776 和相对正式实测值 -1,728。整图周期下降 4.734%，conv2 周期下降 9.036%。

十类分数顺序为 airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck：

`23, 53, -26, -53, -52, -71, -72, -56, 33, 37`

正式与候选全部相同，预测类别均为 automobile。逐次结果见 board_runs.csv（board_runs.csv），分阶段统计见 phase_summary.csv（phase_summary.csv），完整 worker 回执见 raw_receipts.jsonl（raw_receipts.jsonl），连接和固件切换回执见 board_statuses.json（board_statuses.json）。本轮 27 次推理的宿主请求时间中位数为 5.971 ms，仅作记录，不当作 FPGA 周期时间。

## 复位、切换和重载

- 候选位流重新加载 3 次，每次加载后运行 3、3、2 次，结果一致。
- 候选执行 image 与 image10 固件切换 3 轮，每轮两次 `firmware_written=true`，切换后分数和周期一致。
- 正式回切一次仍为 19,123 / 36,504，随后候选最终重载仍为 17,395 / 34,776。
- 所有阶段十分数、预测、时钟、conv1、pool+FC 均一致；候选 conv2 和整图周期无波动。

自动核对共 19 项，全部通过，见 summary.json（summary.json）。本轮最终板端错误列表为空，见 board_errors.json（board_errors.json）。

## 采用建议

建议采纳第12天分布式 RAM 候选进入正式集成。板端十分数零差异，conv2 和整图周期均减少 1,728，复位、固件切换和多次位流重载行为稳定。资源代价为相对正式归档增加 492 LUT、73 FF 和 172 个分布式 RAM LUT，BRAM 不增加；建立余量仍为 +0.967 ns。

正式替换时保留当前 37,100 B 固件，不改调度和指令。生产 RTL、正式位流和正式固件本轮均未修改。未做视频或排练。

## 可重复命令

在 `01_项目源库_整合版` 下执行。完整命令会重新构建 shared 候选、加载正式和候选位流、跑 27 次推理并重新生成报告：

```powershell
.\results\bench\night_road_next10\day13_board_validation\run_all.ps1
```

只重跑板端并汇总，不重新构建位流：

```powershell
.\results\bench\night_road_next10\day13_board_validation\run_board_validation.ps1
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_board_validation/summarize_board.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_board_validation/make_report.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_board_validation/make_manifest.py
```

只重建候选位流：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day13_board_validation/build_candidate.py --force
```

脚本默认使用 `E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat`、`E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src` 和 `04_本机运行/本机配置/board-ssh.xml`。构建前核对固件大小和 SHA-256，避免误用其他 current12 副本。

## 文件

| 文件 | 内容 |
|---|---|
| build.json（build.json） | 最终 shared 候选构建参数、哈希、资源和时序 |
| resource_summary.json（resource_summary.json） | 正式归档与候选资源比较 |
| board_runs.csv（board_runs.csv） | 27 次推理的分数、周期、时钟和请求信息 |
| phase_summary.csv（phase_summary.csv） | 各阶段周期和分数统计 |
| summary.json（summary.json） | 19 项自动核对和采用建议 |
| raw_receipts.jsonl（raw_receipts.jsonl） | 每次连接、切换和推理的完整 worker JSON 回执 |
| board_statuses.json（board_statuses.json） | 连接状态和3轮固件切换回执 |
| board_errors.json（board_errors.json） | 最终本轮错误列表，空 |
| board_validation.log（board_validation.log） | 最终板端运行日志 |
| manifest.json（manifest.json） | 交付文件哈希和正式文件保留哈希 |
| initial_cifar_adaptive_board.log（initial_cifar_adaptive_board.log） | 首次配置不符的板端日志 |

## 阻塞

最终 shared 候选构建和全部板端项目无阻塞。首次 `cifar-adaptive` 配置不支持固件切换的问题已通过改用正式 shared 配置解决，原始错误记录已保留。
