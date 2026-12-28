# 12×12 首层 5×2 候选验证

## 结论

5×2 候选通过本次电脑整数检查和整固件 Icarus 对照。45 个输入共 72,000 个首层输出字节、450 个最终分数均与朴素整数卷积和正式版一致，未发现首个差异。同一输入、同一正式 20 VRF RTL 下，首层 16,304→13,543 周期，整图 39,793→37,032 周期，整图减少 2,761 周期（6.9384%）。固件增加 52 B，可用栈减少 56 B，仍有 18,412 B。

该候选值得作为实板 A/B 的候选或对照；若已有更优且已验收的首层配置，则不必优先单独上板。本次没有运行 PYNQ。

## 逐字节与分数检查

- 模型：`03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected`。
- 输入：24 张真实车辆照片、12 个道路裁剪、4 个边缘明显色差图、5 个饱和正负值图，共 45 个。
- 每个输入比较 10×10×16=1,600 个首层字节，并比较最终 10 个分数。
- 候选和正式版的首层、第二层都与独立朴素整数卷积一致；候选与正式版逐字节一致；最终 450 个分数一致。
- 生成结构检查全部通过：y 步长 2、x 步长 5，累加器 v0..v9，权重 v18，乘数 v19，无 spill/reload、无 SVB；最右列使用输入 `a3_6=tile[42]`，输出地址覆盖 `x+4`。
- 详细结果：`day4_byte_check/byte_check.json`、`day4_byte_check/scores.csv`。
- 原始日志：`day4_byte_check_run.log`。

## 整固件 Icarus A/B

同一 `ab_bench12.v` 派生计数器、同一 `image12.mem`、同一 Icarus 仿真器、同一正式 20 VRF RTL。RTL 副本只为 Icarus 移动 `mrun` 声明顺序。周期取固件 `epv_rd_cycle`，分类周期取 conv1 ELF 地址范围内的 `idex_valid`，等待周期取 `ex_stall`。

| 项目 | original12 | day4_5x2 | 变化 |
|---|---:|---:|---:|
| conv1 周期 | 16,304 | 13,543 | -2,761（-16.9345%） |
| conv2 周期 | 19,231 | 19,231 | 0 |
| 整图周期 | 39,793 | 37,032 | -2,761（-6.9384%） |
| 权重 LVB 次数 | 720 | 360 | -360 |
| 标量 load 总数 | 1,920 | 1,716 | -204 |
| host 输入字节 load | 432 | 432 | 0 |
| packed RGB load | 1,488 | 1,284 | -204 |
| 输出 store | 400 | 400 | 0 |
| 栈 store | 192 | 200 | +8 |
| image10.bin | 36,216 B | 36,268 B | +52 B |
| resident.bin | 23,056 B | 23,108 B | +52 B |
| 可用栈 | 18,468 B | 18,412 B | -56 B |

首遍打包分数、镜像决定和最终 10 个分数全部一致。最终分数为 `23, 53, -26, -53, -52, -71, -72, -56, 33, 37`。周期、指令、等待和标量地址计数守恒检查全部为 true，未分类 load 为 0。

- 汇总：`day4_ab/day4_ab_metrics.json`。
- 原始计数：`day4_ab/counts.txt`。
- 正式版日志：`day4_ab/original12/simulation.log`。
- 候选版日志：`day4_ab/day4_5x2/simulation.log`。
- 命令与原始输出：`day4_ab_run.log`。

## AutoTile 现有测试

命令：

```powershell
python -B -m pytest 02_验证与工具/tools/autotile/tests -q -p no:cacheprovider
```

实际结果：36 passed，4 failed。原始日志为 `day4_autotile_test.log`。

1. `test_legacy_three_by_four_conv2_source_remains_byte_identical`：期望 hash `87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563`，实际 `5a6aad8c2a9210161e65a49ff65f8fae8ff8578ea72fedadd58b8ba556db02a1`。
2. `test_twelve_pixel_four_rows_default_is_byte_identical`：期望 hash `73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e`，实际 `8999d9168371d3a6cee3bae014a564f275827e2b7ea7acb32a03b0dc449b5673`。
3. `test_explicit_twelve_pixel_conv1_tiles_cover_ten_by_ten[tile0-rows0-cols0]`：`test_autotile.py:753` 把 `Layer` 当切片，`first[start:start+3]` 抛出 `TypeError`。
4. `test_explicit_twelve_pixel_conv1_tiles_cover_ten_by_ten[tile1-rows1-cols0]`：同一 `Layer` 切片错误。

前两项直接调用生成器且未传 `conv1_wide_tile`，当前仍走 `wide_rgb-tiled` 2×3 路径，不是构建默认 5×3 导致；更像是其他生成器改动后旧 hash 未更新。后两项尚未执行到分块断言。本次只运行现有测试，没有修改测试文件。

## 复跑命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 03_实验与结果/results/bench/conv1_12_vrf20_next/day4_check_conv1_12.py --candidate-src E:/codexproject/epv32_20vrf_next10/day4_5x2/image10/src --formal-src E:/codexproject/epv32_20vrf_next10/original12/image10/src --out 03_实验与结果/results/bench/conv1_12_vrf20_next/day4_byte_check
python -B 03_实验与结果/results/bench/conv1_12_vrf20_next/day4_ab_profile.py --formal E:/codexproject/epv32_20vrf_next10/original12 --candidate E:/codexproject/epv32_20vrf_next10/day4_5x2 --out 03_实验与结果/results/bench/conv1_12_vrf20_next/day4_ab
python -B -m pytest 02_验证与工具/tools/autotile/tests -q -p no:cacheprovider
```
