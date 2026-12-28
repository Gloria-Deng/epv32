# 端侧神经网络加速芯片增强版工程验收

在 20 VRF、12×12 首层 5×3 版上，实板确认第二层 bias 复用每张节省 92 周期。工程已修正道路全图三块覆盖、单独关闭 bias 复用时的固件构建选项，以及 PPT 数字统计输出的排列顺序。正式包为 `端侧神经网络加速芯片_高校赛道_第二层bias复用与道路三块覆盖复核版_20261207.zip`。

## 芯片与固件

同一块 PYNQ-Z2 的时钟为 30.303 MHz。第二层只把 bias 固定到 v18，每个输出通道组载入一次；权重、乘数、首层 5×3、量化和第二位流均不变。

| 实板输入 | 正确数 | 38 项差异 | conv2 | 整图平均 | 整图 P95 |
|---|---:|---:|---:|---:|---:|
| 23,645 张八来源 | 12,863 | 0 | 19,227→19,135 | 36,603.58→36,511.58 | 36,608→36,516 |
| 333 个固定车辆 | 13 | 0 | 19,227→19,135 | 36,603.32→36,511.32 | 36,606→36,514 |

全部 23,645 张的 conv2 和整图周期都恰好减少 92，conv1 和 pool+FC 逐行不变。Icarus 整固件 A/B 的十个分数、镜像决定和镜像周期逐项相同，独立朴素卷积 63 个输入、64,512 字节零差异。AutoTile 回归 40/40。

正式固件位于 `03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz`。图像和常驻固件分别为 37,100 B、23,940 B，可用栈 17,580 B 为链接布局余量。位流与上一版相同。

正常 12×12 构建默认采用 bias 复用。原增强版仅指定 `-ReuseWideConv2Bias off` 时会连带改变第二层配置；修正后，这一个开关即可恢复上一版首层 5×3 的五个程序。独立解压后的三档分别为当前 12×12、旧 12×12（`-Conv1WideTile off`）与当前 10×10，每档五个，共十五项对照。单独关闭 bias 复用另作五项。[逐图板端复跑与输入](independent_board.zip) · [第二层采纳记录](../conv2_4x4_bias_reuse_20261206/README.md)

## 第二层周期分解

对改动前正式固件做 Icarus 逐周期互斥分类，得到 19,059 个 EX 活跃周期、14,244 条提交指令、4,815 个停等周期：

| 类别 | 周期 | 占比 |
|---|---:|---:|
| 权重 LVB | 3,456 | 18.13% |
| bias/multiplier LVB | 120 | 0.63% |
| 输入标量读 | 4,048 | 21.24% |
| VMAC4S | 9,216 | 48.36% |
| 量化、ReLU、写回 | 512 | 2.69% |
| 其它 | 1,707 | 8.96% |

Icarus 固件计数窗口为 19,231，板端为 19,227，EX 活跃区为 19,059。六类完整解释 19,059，不把窗口差强行并入其它。逐周期 CSV、576 条权重事件和 2,304 条输入事件均已保存，19 项复算检查全部通过。[完整报告](../conv2_12_profile_20261206/README.md)

## 道路搜索与分类

在 182 个区内完整漏检目标上，局部放大新增 1 个选中且分对。另 111 个部分可见或区外目标上，中央正方形 1.0 选中 10 个、分对 2 个。旧三块实验只沿纵向移动，101 张横图实际送入三份相同的中央区域。修正后三块同样选中 10 个，分对 0 个，与中央单块相比替换了 2 个选中目标。[原图取块与逐车结果](../road333_search_scale_20261206/README.md)

另取 152 帧、182 个目标（MIO 108 个、TrafficNight 两个日期 74 个）。现行 0.76 为 32 个选中、10 个选中且分对，中央 1.0 为 43、13，修正三块为 38、10。三块与中央单块相比，有合适候选的目标从 62 增至 71，却少认对 3 辆。夜间 74 个目标在四种配置中均无合适候选。253 个修正三块分类输入的 2,530 项分数及 253 个预测均经实板逐项比对。[独立复验明细](../road_followup_independent_20261206/README.md)

在 333 个人工框上，用相同十类权重分别测试了严格紧裁、1.24 倍取景带上下文、既有训练标记取景。三者为 15/333、27/333、28/333，在夜间分别为 0/225、3/225、10/225。当前固件已复跑 333 个严格紧裁，3,330 项分数及 333 个预测与电脑一致。夜间严格紧裁的 225 个预测全部落在其余八类。仅比较汽车与卡车两项分数（同分取汽车）时认对 86/225，始终猜汽车则认对 133/225。无车帧误触发率和新夜间拍摄组是下一步采用决定所需的数据。[三种取景的逐图分数](../road333_tight_crop_20261206/predictions.csv)

## 复现

在独立解压目录运行：

```powershell
$work = 'E:/codexproject/epv32_enhanced_rebuild'
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -OutputDirectory "$work/current12"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -Conv1WideTile off -OutputDirectory "$work/legacy12"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory "$work/current10"
./02_验证与工具/tools/build_shared_inference.ps1 -PrepareOnly -ImageHighBundle 03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected -ReuseWideConv2Bias off -OutputDirectory "$work/preceding5x3"
python -B -m pytest 02_验证与工具/tools/autotile/tests -q -p no:cacheprovider
& ./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz -InputPath demo/pynq_z2/deer_test26.png
```

旧 12×12 实板使用 `03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz`。道路准确裁剪输入为 `03_实验与结果/results/bench/road333_tight_crop_20261206/exact_bbox_views.npz`，独立复验输入为 `03_实验与结果/results/bench/road_followup_independent_20261206/validation/views.npz`。

## 采用决定

保留现有 20 VRF、图像模型及道路 0.76 正式入口。夜间研发先测候选在哪一步消失，再用已知车框改进十类整数模型；两项都按同一辆车最终选中且分对评估。芯片继续研究 20 VRF 下可复用的输入读取。当前向量编号为五位，直接使用 v32、v33 需要额外的寻址设计。[RTL 寄存器实现](../../../../01_设计源码/rtl/epv32_epv.v)

设计报告已更新三个搜索方式的实测数。32 页答辩材料中引用的中央 1.0 与紧裁数据仍成立，355 处数字按现有工具核对，演示文稿无备注页和批注。独立解压重建及正常入口回执随正式包存放在包外 `02_正式提交`。
