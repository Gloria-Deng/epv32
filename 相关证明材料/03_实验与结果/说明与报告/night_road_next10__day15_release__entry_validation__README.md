# 普通入口发布配置无板卡校验

在 `01_项目源库_整合版` 目录运行以下三条命令。它们走真实参数解析和参考模型读取，不读取密码、不创建 Board、不连接板卡。

```powershell
python 02_验证与工具/tools/run_shared_inference.py --overlay-dir 03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz --show-config
python 02_验证与工具/tools/run_shared_inference.py --overlay-dir 03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz --show-config
python 02_验证与工具/tools/run_shared_inference.py --overlay-dir 03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz --show-config
```

实际结果：

| 发布目录 | input_size | 读取的参考模型尺寸 | prefer_resident | image_model | 退出码 |
|---|---:|---:|---|---|---:|
| image_night12_wbuf36_resident_30mhz | 12 | 12 | true | image10 | 0 |
| image_night12_wbuf36_independent_30mhz | 12 | 12 | false | image10 | 0 |
| image10_wbuf36_resident_30mhz | 10 | 10 | true | image10 | 0 |

current12 两档读取 `03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected`，current10 读取 `03_实验与结果/results/bench/cifar10x10_20261204`。`--show-config` 还核对发布目录的 `cifar_input10.txt` 首项与配置尺寸一致。校验脚本按位流 SHA-256 对应到第 14 天归档 `board_statuses.json`，核对三档 ready 信息中的 image10 尺寸分别为 12、12、10，resident_firmware 分别为 true、false、true，本轮不重新连接板卡。完整原始输出见 validation_output.txt（validation_output.txt），机器可读汇总见 summary.json（summary.json）。

另外四项检查也通过：

- current10 加 `--road-framing context` 后仍由配置决定 10×10，不采用道路入口原有的 12×12 默认值，见 current10_road.log（current10_road.log）。实际道路入口在 Board ready 后核对尺寸，再把该尺寸传给 RoadPreparation.prepare。
- 没有 weight_buffer.json 的旧目录 `image10_conv1_4x4_30mhz` 加 `--image-10` 后沿用旧 HIGH_IMAGE_WEIGHT_DIRS/默认参考模型逻辑，得到 10×10，见 legacy_image10.log（legacy_image10.log）。旧目录 `image_night12_conv2_bias_reuse_30mhz` 加 `--image-10` 后从旧参考模型得到 12×12，见 legacy_image12.log（legacy_image12.log）。
- 显式 `--image-model-dir 03_实验与结果/results/bench/image_resolution_20261205/mixed12` 覆盖发布目录中的参考模型，见 explicit_model_override.log（explicit_model_override.log）。
- server.Board 接收配置中的 `prefer_resident=False`，见 server_board_config.log（server_board_config.log）。

重跑全部八项检查：

```powershell
python 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/validate_entries.py
```

本轮输出：`PASS: 8 checks; board_connected=false`。

## 普通入口实板复跑

随后用同一连接分别加载三个发布目录，每个目录先处理一张普通图片，再处理同一组 32 张带标签图片。三条可直接运行的命令：

```powershell
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz -InputPath demo/pynq_z2/deer_test26.png -ImageTestPath 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/labelled_32.npz -ImageResults 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/board_current12_resident.csv -Timings
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz -InputPath demo/pynq_z2/deer_test26.png -ImageTestPath 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/labelled_32.npz -ImageResults 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/board_current12_independent.csv -Timings
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz -InputPath demo/pynq_z2/deer_test26.png -ImageTestPath 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/labelled_32.npz -ImageResults 03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/board_current10_resident.csv -Timings
```

批量执行同一组命令：

```powershell
./03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/run_board_entries.ps1
```

| 配置 | 普通图周期 | 32 张正确数 | 32 张平均周期 | 实际加载方式 |
|---|---:|---:|---:|---|
| current12 常驻 | 34,784 | 26/32 | 34,783.25 | resident.bin |
| current12 独立 | 34,774 | 26/32 | 34,773.25 | image10.bin |
| current10 常驻 | 21,295 | 25/32 | 21,296.44 | resident.bin |

三档的 320 个十分数均由批量入口与对应整数参考逐项核对，单遍策略一致。普通图、道路单框、图像转关键词也已实跑；N01008 原图的单框道路结果为 car，关键词程序返回 12 个分数。可选 `-RoadMaxObjects 3` 在同一原图上输出 3 个对象、3 次分类，整请求 67.571 ms。原始日志和 CSV 在本目录，机器可读核对见 board_validation_summary.json（board_validation_summary.json）。
