# 第二层卷积合并重量化和 ReLU

第二层卷积的有符号 32 位累加值原先先经 `VREQ4` 四通道重量化，再发一条 `VRELU8`。新增 `VREQ4.RELU` 复用原 Q31 乘法、舍入右移、零点和饱和电路，在写回前把负数置零。四通道结果的值与原两条指令相同，卷积仍使用同一组权重和同一访存顺序。保留原有指令编码及配置寄存器行为。构建时用 `-FuseConv2RequantRelu` 同时启用 FPGA 支持和第二层固件。 处理器（../../../../01_设计源码/rtl/epv32_epv.v） · 内核生成（../../../../02_验证与工具/tools/autotile/codegen.py）

## 同权重实板结果

| 输入与模式 | 正确数 | 旧第二层每遍 | 新第二层每遍 | 整网平均每张节省 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 官方 10,000 张，10×10 均衡 | 6,140 → 6,140 | 15,789 | 15,645 | 222.29 周期 |
| 既有夜景及航拍，12×12 单遍 | 1,174 / 2,268 不变 | 28,381 | 28,125 | 256 周期 |
| 预留无卡车夜景，12×12 单遍 | 128 / 225 不变 | 28,381 | 28,125 | 256 周期 |
| 预留正负夜景，12×12 单遍 | 94 / 135 不变 | 28,381 | 28,125 | 256 周期 |

共 12,628 次提交的首遍和最终十类分数、镜像分数以及 5,437 次镜像选择逐项相同。10×10 网络每遍第二层少发 144 条独立 ReLU，整网单遍省 144 周期、双遍省 288 周期。12×12 网络第二层和整网均省 256 周期，在 30.303 MHz 相当于约 8.45 微秒。夜景研究图按提交的取景和相应标注计数。同一原图可能分别以不同取景提交。 逐图整数分数与周期（board_pairs.zip） · 汇总（cycles.csv） · 夜景分类的逐机位复查（../image_night_false_truck_20261205/README.md）

布局布线后，建立余量从 0.522 ns 到 1.949 ns，保持余量从 0.018 ns 到 0.045 ns。LUT 从 12,867 到 12,585，寄存器从 4,079 到 4,078，块 RAM 13、DSP 20。夜景常驻程序由 22,540 到 22,476 字节。 时序报告（../../pynq_z2/image_night_vehicle_fused_30mhz/timing_summary_routed.rpt） · 资源报告（../../pynq_z2/image_night_vehicle_fused_30mhz/utilization_placed.rpt）

## 正常入口与重建

```powershell
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -Balanced -InputPath $photo

& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -RoadFraming Aerial `
  -AerialVisDroneModel $onnx -AerialTarget Truck `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night_vehicle_fused_30mhz -InputPath $photo

& ./02_验证与工具/tools/build_shared_inference.ps1 -FuseConv2RequantRelu -ReuseClassifierInput `
  -OutputDirectory E:/codexproject/epv32_fused10
& ./02_验证与工具/tools/build_shared_inference.ps1 -FuseConv2RequantRelu -ReuseClassifierInput `
  -ImageHighBundle 03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck `
  -OutputDirectory E:/codexproject/epv32_fused12
```

两套固件复用同一份新 FPGA 配置。分别运行两套完整构建会分别生成可独立使用的 `shared` 目录。使用已有的新 FPGA 配置复现时，构建加 `-PrepareOnly`，把同目录的 `.bit` 和 `.hwh` 与生成的 `shared` 合用。使用原有 FPGA 配置时去掉 `-FuseConv2RequantRelu`。解压目录从正常入口接板时，用 `-CredentialPath` 指定既有登录文件。

同一份新 FPGA 配置复测 38 分 49 秒混噪录音。总命中 68 / 192，混噪命中 28 / 96，两类误触发分别 6 次、0 次。9,313 个窗的 111,756 个分数、各窗触发决定与上次实板逐项相同。 统计（unpacked_original_mix.csv） · 逐窗输出（unpacked_original_mix.zip）

从两套独立目录重建夜景配置，1,011,391 个 FPGA 配置字、八个固件及其运行文件的内容一致。硬件交接文件只改变生成时间和本地固件目录。从解压工程切换图像和短语音，重复图片的分数与周期一致。两段短语音在新旧配置均分别判为 `yes` 和 `no`，判为 `no` 的样例实际标注为 `yes`。20 条扩展指令的 RTL 和机器码编码一致，整数参考的 388 项检查及 AutoTile 的 29 项现有检查通过。 独立重建（independent_rebuild.csv） · 解压混合提交（unpacked_switch.csv）
