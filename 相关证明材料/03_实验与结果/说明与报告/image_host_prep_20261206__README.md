# 正式道路入口主机端读图优化（2026-12-06）

## 结论

同一张夜间原图、同一个已知框、同一条 `--road-framing aerial --road-box ...` 入口，在同一进程内交替测量，各 n=61、预热 5 对：

| 实现 | 场景 | 中位 ms | P95 ms |
| --- | --- | ---: | ---: |
| 原始实现 | 每次重新解码、重新全图缩放 | 40.64 | 48.04 |
| task-9 前：只缓存解码图 | 同一文件重复请求 | 28.57 | 29.87 |
| 当前：解码图 + 全图 32×32 数组 | 同一文件重复请求 | **0.74** | **1.20** |
| 原始实现 | 每次冷缓存 | 64.56 | 67.32 |
| 当前实现 | 每次冷缓存 | 63.28 | 65.48 |

当前重复请求比原始实现中位降低 **39.90 ms（98.18%）**。单独比较 task-9 前后，重复请求从 28.57 ms 降到 0.74 ms，中位减少 **27.83 ms（97.38%）**；冷缓存中位从 63.69 ms 变为 63.12 ms，基本持平。

当前只缓存三类纯图像派生数据：解码后的 RGB 图、该图全图 `ORDINARY` 32×32 Lanczos 数组，以及自动定位输入数组。定位、道路裁剪、上下文混合、面积缩放和 INT8 量化仍逐次执行；不缓存定位框、最终 INT8 或模型输出。每张图片只发送一次时，收益来自下文的并行准备。

自动定位入口另缓存 `locator_input()` 的 BGR/NCHW float32 数组，键为编码内容 SHA-256、side、view。ONNX 定位器仍逐次运行。同一夜间图自动请求各 n=61：task-12 前中位/P95 为 15.84/17.81 ms，task-12 后为 **7.35/9.63 ms**，中位减少 **8.49 ms（53.59%）**。133 次请求对应 133 次 ONNX forward，没有缓存定位结果。

task-13 在缓存启用且 `ORDINARY` 尚未计算时，用两个线程并行准备全图数组和定位输入，再串行执行 ONNX。完整冷路径 n=61 为 72.78/P95 78.16 ms 与 61.97/P95 68.44 ms，中位减少 **10.81 ms（14.85%）**，配对差中位 −10.02 ms。重复缓存路径保持原逻辑，n=61 为 10.32/P95 12.56 ms 与 10.35/P95 15.01 ms，中位基本不变。

历史第 9 天报告中的 41.14 ms 是当时机器和负载下的准备耗时。本轮原始实现中位约 40.64 ms，与历史值接近；不同轮次的绝对耗时会随负载变化，因此结论只采用同轮、同进程、交替排序的数据。

## Profile：最大项在哪里

原始路径逐段测量（7 次中位）与 cProfile 指向两个主项：

| 阶段 | 中位 ms |
| --- | ---: |
| JPEG 解码 | 27.98 |
| 全图 Lanczos 到 32×32（上下文底图） | 26.67 |
| 车辆局部 Lanczos | 0.20 |
| 上下文混合 | 0.09 |
| `area_pixels` 面积缩放 | 0.047 |
| 量化与 HWC 视图 | 0.016 |

task-9 前只缓存解码图，重复请求仍为约 28.57 ms，剩余主要工作正是全图 Lanczos。当前把同一个 `frame(image, ORDINARY)` 的 NumPy 数组随解码图一起缓存，热路径 cProfile 中只剩一次车辆局部 `frame`，不再出现全图 32×32 resize。

自动定位路径单独测量：模型实际输入为 208×208，BILINEAR resize 与 BGR/NCHW float32 转换合计约 **9.50 ms**（P95 11.02 ms），ONNX forward 约 **7.10 ms**（P95 8.29 ms）。因此 task-12 只缓存前者，后者仍占热路径主要时间。

原始采样见 baseline_profile_baseline.json（baseline_profile_baseline.json），当前热路径见 current_profile.json（current_profile.json）。

## 实现与安全边界

正式入口修改 run_shared_inference.py（../../../../02_验证与工具/tools/run_shared_inference.py）：

- `DecodedImageCache` 对每次读到的完整编码字节计算 SHA-256，以内容而非路径或时间戳为键。
- 只保留一个解码后的 RGB 图、其 Pillow 源对象、该图的全图 `ORDINARY` 32×32 RGB 数组，以及一个定位输入 float32 数组。
- 解码 RGB 像素超过 128 MiB 时不缓存；派生数组仅 32×32×3 = 3072 字节。128 MiB 不是进程 RSS 上限。
- 缓存持有源对象，冷路径不调用 `Image.copy()`；替换缓存时关闭旧图像、旧源并丢弃旧派生数组。
- 文件内容变化会同时使解码图和派生数组失效。
- `ordinary_pixels()` 只返回纯图像数组；`detail()`、`aerial_detail()`、`aerial_frame()`、`aerial_region()` 新增可选 `ordinary` 参数，默认仍按原逻辑计算。
- `locator_pixels(image, side, view)` 只缓存 `locator_input()` 的 float32 BGR/NCHW 数组，键为当前编码内容 digest、side、view；不调用 ONNX。
- `ReferenceLocator.vehicle_boxes()` 每次仍调用 `self.forward(blob)`。可选 `input_cache` 只改变输入准备，不改变定位框或输出。
- `parallel_auto_inputs()` 只用两个线程准备 `ORDINARY` 与定位输入；正式入口仅在自动航拍、缓存启用且 `ORDINARY` 尚未计算时调用。已知框、重复缓存和 `--road-no-image-cache` 均不调用。
- 定位器每次重新运行。自动定位验证中两次请求产生三次定位器调用，派生数组只计算一次。
- `--road-no-image-cache` 完全关闭解码与派生数组缓存，退回原始逐次解码、逐次全图缩放行为。

定位相关修改：

- vehicle_locator.py（../image_vehicle_locator_20261205/vehicle_locator.py）：新增 `ordinary_frame(image)`，封装原 `frame(image, ORDINARY)`。
- subject_detail.py（../image_vehicle_locator_20261205/subject_detail.py）：`detail(..., ordinary=None)`。
- aerial_crop.py（../image_vehicle_locator_20261205/aerial_crop.py）：向 `aerial_detail`、`aerial_frame`、`aerial_region` 传递可选数组，并向自动定位传递可选 `input_cache`。
- reference_locator.py（../image_vehicle_locator_20261205/reference_locator.py）：`ReferenceLocator` 接受可选 `input_cache`，`vehicle_boxes()` 只缓存输入准备，ONNX forward 逐次执行。

cifar_pixels.py（../../../../02_验证与工具/tools/cifar_pixels.py） 与最初修改前快照完全一致，未改变面积权重、浮点运算或量化公式。未改 RTL、固件或构建文件。

## 逐字节与定位一致性证据

测试图：`DJI_20231031220350_0017_V.JPG`，608,470 字节；已知框 `(1376.685, 811.0, 154.641, 54.0)`，12×12 输出。

- 最终 INT8 为 `12×12×3 = 432` 字节，SHA-256：
  `658eefc392c56d31678f405620ae192693ade0043158cab7d1888a4a3bc232a3`。
- 当前热缓存 61 个样本、冷缓存 61 个样本逐一与原始实现 `np.testing.assert_array_equal`。
- task-9 前后热/冷各 61 个样本也逐一与原始实现逐字节一致。
- 274 张夜间原图逐张比较：解码 RGB、全图 `ORDINARY` 数组、最终 INT8、归一化框/裁剪视图/局部尺寸、本地 INT8 模型全部分数和标签全部一致。
- 274 张全部为缓存未命中，同时逐个重新计算 `ordinary_frame()` 验证派生数组，避免只靠缓存命中掩盖差异。
- 已知框连续三次请求：解码图命中 2 次、派生数组命中 2 次，三次 INT8 和分数完全一致，标签为 `automobile`。
- 自动取景最终 INT8 SHA-256：`515816d5818e54731e15c0d66f3d37a661033a305e7db994c3404c1baabce50c`；基线/当前 INT8 与全部分数一致。
- 定位输入直接验证 content/side/view 键：重复键命中 1 次，view 变化和 side 变化各未命中 1 次；输出为 float32 `(1, 3, 208, 208)`，与直接 `locator_input()` 逐字节一致。
- 并行准备验证：准备阶段 ONNX 调用为 0；并行与串行帧、INT8、分数逐字节一致，随后两次自动取景对应两次 ONNX forward。
- 自动航拍定位器：基线/当前框逐分量一致，两次自动取景各执行三次定位器调用，输出数组一致；另比较非默认 `locate_box()` 车辆框及其 detail 裁剪，完全一致。基线与当前均实际执行 4 次 ONNX forward。当前派生数组命中 2 次、未命中 1 次，定位输入命中 2 次、未命中 2 次。
- PNG、WebP、普通 JPEG、灰度 JPEG、CMYK JPEG、EXIF 旋转 JPEG 的首次/重复读取及派生数组均与原逻辑逐字节一致；内容变化、字节预算禁用、开关禁用测试通过。

完整证据：validation.json（validation.json）、validation_photos.csv（validation_photos.csv）。分数与标签使用正式夜间模型 `03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck` 的本地 INT8 参考实现；本轮未把本地参考结果冒充为新的实板测试。

另用进程内假 Board 调用真实 `run_shared_inference.main()` 道路闭包：已知框与自动定位各缓存开/关两次。已知框四次上传均为相同的 432 字节；自动定位四次上传也均为相同的 432 字节，SHA-256 为 `515816d5818e54731e15c0d66f3d37a661033a305e7db994c3404c1baabce50c`。缓存开时解码、派生数组各命中 1 次，定位输入命中 2 次；已知框与关闭模式并行调用为 0，自动冷缓存仅调用 1 次。见 entry_smoke.json（entry_smoke.json）。该测试只证明入口接线与上传字节，不冒充实板推理。

## 冷路径与重复请求收益

task-9 专项对照只改变是否缓存全图数组，两种实现都缓存解码图：

| 场景 | 只缓存解码图中位/P95 ms | 当前中位/P95 ms |
| --- | ---: | ---: |
| 重复请求，n=61 | 28.57 / 29.87 | 0.74 / 1.07 |
| 每次冷缓存，n=61 | 63.69 / 69.53 | 63.12 / 74.26 |

冷缓存没有增加全图计算：首次请求仍只计算一次 `ORDINARY` 数组，与 task-9 前相同。冷路径 P95 受主机负载波动明显，应以同轮原始实现对照为准；最终原始/当前冷缓存为 64.56/67.32 ms 与 63.28/65.48 ms，未见明显变慢。

原始样本与汇总：task9_paired.json（task9_paired.json）、task9_paired_samples.csv（task9_paired_samples.csv）、task9_cold.json（task9_cold.json）、task9_cold_samples.csv（task9_cold_samples.csv）。当前对原始实现的完整对照：paired_comparison.json（paired_comparison.json）、cold_comparison.json（cold_comparison.json）。

## 自动定位输入缓存收益

task-12 专项对照保持 task-9 的解码图和全图数组缓存不变，只改变是否缓存 `locator_input()`：

| 场景 | task-12 前中位/P95 ms | 当前中位/P95 ms |
| --- | ---: | ---: |
| 重复自动请求，n=61 | 15.84 / 17.81 | 7.35 / 9.63 |
| 每次冷缓存，n=61 | 52.13 / 54.63 | 52.37 / 54.46 |

热缓存中位减少 8.49 ms（53.59%），配对差中位 −8.38 ms。冷缓存中位差 +0.24 ms（0.46%），P95 差 −0.17 ms，未见明显变慢。冷缓存只增加键构造和约 0.5 MiB 数组保留，不增加 resize 或 ONNX 计算。每轮 133 次请求均实际执行 133 次 ONNX forward。

原始样本与汇总：task12_paired.json（task12_paired.json）、task12_paired_samples.csv（task12_paired_samples.csv）、task12_cold.json（task12_cold.json）、task12_cold_samples.csv（task12_cold_samples.csv）。

## 自动定位冷路径并行准备

task-13 只比较解码后的输入准备顺序，其他缓存与模型配置相同：

| 场景 | 串行中位/P95 ms | 并行中位/P95 ms |
| --- | ---: | ---: |
| 每次冷缓存，n=61 | 72.78 / 78.16 | 61.97 / 68.44 |
| 重复缓存，n=61 | 10.32 / 12.56 | 10.35 / 15.01 |

冷路径中位减少 10.81 ms（14.85%），P95 减少 9.72 ms，配对差中位 −10.02 ms。并行线程产生的定位输入被写入同一内容/side/view 缓存，ONNX 直接读取，不重复准备。重复路径不进入并行分支，中位差 −0.03 ms。串行与并行各 61 个样本、两轮预热及参考请求合计 133 次 ONNX forward，次数完全一致；所有 INT8 样本逐字节相同。另用 n=31 独立复测，中位 76.99→65.25 ms（−15.25%），配对差中位 −10.34 ms，结论一致。

原始样本与汇总：task13_cold.json（task13_cold.json）、task13_cold_samples.csv（task13_cold_samples.csv）、task13_paired.json（task13_paired.json）、task13_paired_samples.csv（task13_paired_samples.csv）。

## 已拒绝的优化

1. **Pillow `reducing_gap` 两段式 Lanczos**：同一夜间图最终 INT8 有 17–47 字节不同（最大绝对差 1），不满足逐字节约束。详见 reducing_gap_probe.json（reducing_gap_probe.json）。
2. **OpenCV JPEG 解码替代**：接入正式入口后，额外 BGR→RGB 转换和 NumPy→Pillow 拷贝使配对总准备耗时从约 62.10 ms 增至 83.60 ms（n=61）。该候选已完全撤回。
3. **OpenCV 零拷贝解码复核**：Pillow 解码中位约 27.9–29.4 ms；`cv2.imdecode + Image.frombuffer(raw BGR)` 约 32.9 ms，`frombytes` 约 44.5 ms，负 stride `fromarray` 约 52.5 ms。四种方式逐字节一致，但都更慢，未改正式代码。
4. **OpenCV 通用插值**：`INTER_LANCZOS4`、`INTER_AREA`、`INTER_LINEAR` 均与 Pillow Lanczos 的 RGB 输出不同；Lanczos4 最大 RGB 差 70。详见 decoder_resize_probe.json（decoder_resize_probe.json）。

咨询过的 Pillow 定点重采样算法参考保存在 pillow_Resample_reference.c（pillow_Resample_reference.c），来源为 <https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c>；正式实现没有复制该 C 代码。

## 复现

在工程根目录运行（本机 Python 3.11.9、NumPy 2.4.6、Pillow 12.2.0）：

```powershell
# 当前实现对照原始实现：重复请求与冷路径
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_host_prep.py --samples 61
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_host_prep.py --samples 61 --cold

# task-9 专项：只缓存解码图 vs 再缓存全图 ORDINARY 数组
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_ordinary_cache.py --samples 61
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_ordinary_cache.py --samples 61 --cold

# task-12 专项：自动定位输入缓存，ONNX 仍逐次运行
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_locator_input_cache.py --samples 61
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_locator_input_cache.py --samples 61 --cold

# task-13 专项：冷路径并行准备，重复路径保持原逻辑
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_parallel_auto_prep.py --samples 61 --cold
python -B 03_实验与结果/results/bench/image_host_prep_20261206/compare_parallel_auto_prep.py --samples 61

# 逐段 profile 与 cProfile
python -B 03_实验与结果/results/bench/image_host_prep_20261206/profile_host_prep.py --implementation baseline
python -B 03_实验与结果/results/bench/image_host_prep_20261206/profile_host_prep.py --implementation current --output 03_实验与结果/results/bench/image_host_prep_20261206/current_profile.json

# 274 张夜间图、已知框重复请求、自动定位、分数/标签、格式回退与缓存边界
python -B 03_实验与结果/results/bench/image_host_prep_20261206/validate_host_prep.py

# 真实 CLI 道路闭包 + 进程内假 Board（非实板测试）
python -B 03_实验与结果/results/bench/image_host_prep_20261206/test_entry_cache.py

# 已拒绝方案的探针
python -B 03_实验与结果/results/bench/image_host_prep_20261206/probe_reducing_gap.py
python -B 03_实验与结果/results/bench/image_host_prep_20261206/probe_decoders.py
```

正式入口需要关闭全部缓存时，在原道路命令增加 `-RoadNoImageCache`（PowerShell）或 `--road-no-image-cache`（Python）。所有基准输出只写本目录，不覆盖其它实验结果。

## 文件清单

- 当前正式修改：run_shared_inference.py（../../../../02_验证与工具/tools/run_shared_inference.py）、vehicle_locator.py（../image_vehicle_locator_20261205/vehicle_locator.py）、subject_detail.py（../image_vehicle_locator_20261205/subject_detail.py）、aerial_crop.py（../image_vehicle_locator_20261205/aerial_crop.py）、reference_locator.py（../image_vehicle_locator_20261205/reference_locator.py）
- 最初修改前快照：run_shared_inference_before.py（run_shared_inference_before.py）、cifar_pixels_before.py（cifar_pixels_before.py）
- task-9 前快照：task9_before/run_shared_inference.py（task9_before/run_shared_inference.py） 及同目录三个定位文件
- task-12 前快照：task12_before/run_shared_inference.py（task12_before/run_shared_inference.py）、reference_locator.py（task12_before/reference_locator.py）、aerial_crop.py（task12_before/aerial_crop.py）
- task-13 前快照：task13_before/run_shared_inference.py（task13_before/run_shared_inference.py）、reference_locator.py（task13_before/reference_locator.py）、aerial_crop.py（task13_before/aerial_crop.py）
- 基准脚本：compare_host_prep.py（compare_host_prep.py）、compare_ordinary_cache.py（compare_ordinary_cache.py）、compare_locator_input_cache.py（compare_locator_input_cache.py）、compare_parallel_auto_prep.py（compare_parallel_auto_prep.py）、profile_host_prep.py（profile_host_prep.py）、validate_host_prep.py（validate_host_prep.py）、test_entry_cache.py（test_entry_cache.py）
- 计时与一致性：`paired_comparison.json`、`cold_comparison.json`、`task9_paired.json`、`task9_cold.json`、`validation.json`、`validation_photos.csv`、`entry_smoke.json` 及对应原始 CSV

## 本次工程验收的不同照片和大图

原逐图表使用给定框，自动定位和并行检查当时只在同一张图上重复。本次逐张运行 274 张不同照片，串行与并行共执行 548 次真实定位。检测框、候选数、裁剪图、INT8、分数和标签都一致。中位数为 79.93 → 68.61 ms，P95 为 87.04 → 75.61 ms。按照片编号交替先测哪一种方法。复跑使用本目录的 `compare_parallel_auto_prep.py --photo-directory <目录> --output <结果.csv>`。逐图结果（different_photos.csv）

超过默认 128 MiB 解码缓存容量的图使用顺序准备。用一张 8000×6000 的 JPEG 从正式命令上板，开启和关闭缓存时的类别、全部分数及 39,785 个周期一致。整体验收与实板输出（../image_conv1_4x4_20261206/ACCEPTANCE.md）
