# 第 10 天：独立重建、正常入口与最终交付

本日从新目录独立解压研发复核包，重建当前 12×12、旧 12×12、当前 10×10 和关闭 bias 复用的前版 5×3 四档固件。20 项程序逐字节比较全部一致。PYNQ-Z2 上普通图片、6 个人工框和 1 个自动道路请求全部与既有参考一致。

## 三项采用决定

| 项目 | 决定 | 主要原因 |
|---|---|---|
| 检测 | 暂缓 | 亮度版 MIO 退步；416 微调误触发不可验收且旧分类下 MIO 分对下降 |
| 十分类 | 暂缓 | 普通微调八个保留来源全部退步；教师约束仍在多个来源退步 |
| 卷积 | 暂缓 | 8×4 在 20 VRF 内溢出，周期 19,123→89,054，且分数变化 |

正式道路入口继续使用旧 YOLOX-Nano、旧 `vehicle_selected` 和 0.76 搜索区。正式芯片继续使用 20 VRF、首层 5×3、第二层 4×4 bias 复用。详细理由见 DECISIONS.md（DECISIONS.md）。

## 独立解压与重建

工程包：`端侧神经网络加速芯片_高校赛道_未来十天研发复核版_20261207.zip`。

独立解压目录：`E:/codexproject/epv32_next10_final_unpack`。重建目录：`E:/codexproject/epv32_next10_final_rebuild`。

| 构建 | 配置 | 五项程序比较 |
|---|---|---|
| current12 | 12×12，首层 5×3，第二层 4×4 bias 复用 | 5/5 一致 |
| legacy12 | 12×12，`-Conv1WideTile off` | 5/5 一致 |
| current10 | 10×10，首层 4×4，第二层 6×3 | 5/5 一致 |
| preceding5x3 | 12×12，首层 5×3，`-ReuseWideConv2Bias off` | 5/5 一致 |

五项程序为 `image.bin`、`image10.bin`、`resident.bin`、`kws.bin`、`kws_events.bin`，共 20 项，全部逐字节一致。current12 图像固件 37,100 B、常驻固件 23,940 B、可用栈 17,580 B。

包内容核验：5,310 个成员，CRC 通过，无禁止成员；5,308 个源文件与工程目录逐字节一致。README 和研发计划由打包脚本生成，不参与源文件比较。

## 正常入口实板

同一 PYNQ-Z2，30.303 MHz，使用独立重建的 current12 固件和正式位流。

### 普通图片

- 输入：`demo/pynq_z2/deer_test26.png`。
- 预测：`deer`。
- 周期：36,512。
- 十个分数：`-46, -30, -25, -1, 8, -14, -1, -18, -52, -30`。
- 与上一版正式包回执相比，分数差异 0、预测差异 0、周期差异 0。

### 道路入口

- 6 个人工框请求和 1 个自动请求，共 7 个。
- 70 项分数差异 0，7 个预测差异 0。
- 所有请求均为单遍 12×12，周期 36,508–36,514。
- 自动请求只读原图，没有输入人工框、来源名或真实车型。

逐行结果见 board_verification.json（board_verification.json），原始日志见 board/image.log（board/image.log） 和 board/road（board/road/）。

## 新数据与最终评估边界

- 新独立夜间拍摄组：0。
- 已确认无车夜景：0。
- 因此没有新的独立道路最终正确数、误触发率和 P95。
- 第 9 天整理的正式道路指标继续作为开发集记录，不冒充独立最终验收。
- 没有采纳新内核，不需要重跑 23,645 张和 333 个输入的完整实板回归；既有 38 项零差异结果继续有效。

## 源码与文档变化

- 正式 RTL、AutoTile、检测器、分类器和固件未修改。
- `02_验证与工具/tools/package_resident_project.py` 增加 `night_road_next10` 目录，使逐日研发记录进入新包。
- README、MANIFEST 和包内首页增加研发结论与采用决定链接。
- 新包保留原正式包，不覆盖 `第二层bias复用与道路三块覆盖复核版_20261207.zip`。

## 复现命令

在 `01_项目源库_整合版` 下执行：

```powershell
python -B 02_验证与工具/tools/package_resident_project.py '../02_正式提交/端侧神经网络加速芯片_高校赛道_未来十天研发复核版_20261207.zip'
python -B 02_验证与工具/tools/package_resident_project.py '../02_正式提交/端侧神经网络加速芯片_高校赛道_未来十天研发复核版_20261207.zip' --check
```

独立解压后重建：

```powershell
$repo = 'E:/codexproject/epv32_next10_final_unpack'
$out = 'E:/codexproject/epv32_next10_final_rebuild'
$python = 'C:\Users\lenovo\AppData\Local\Programs\Python\Python311\python.exe'
& "$repo/tools/build_shared_inference.ps1" -PrepareOnly -ImageHighBundle "$repo/results/bench/image_cifar102_adaptation_20261205/vehicle_selected" -OutputDirectory "$out/current12" -Python $python
& "$repo/tools/build_shared_inference.ps1" -PrepareOnly -ImageHighBundle "$repo/results/bench/image_cifar102_adaptation_20261205/vehicle_selected" -Conv1WideTile off -OutputDirectory "$out/legacy12" -Python $python
& "$repo/tools/build_shared_inference.ps1" -PrepareOnly -OutputDirectory "$out/current10" -Python $python
& "$repo/tools/build_shared_inference.ps1" -PrepareOnly -ImageHighBundle "$repo/results/bench/image_cifar102_adaptation_20261205/vehicle_selected" -ReuseWideConv2Bias off -OutputDirectory "$out/preceding5x3" -Python $python
```

正常入口：

```powershell
& ./03_实验与结果/results/bench/night_road_next10/day10_delivery/run_board_checks.ps1 -Repo $repo -OverlayDirectory "$out/current12/shared" -OutputDirectory 'E:/codexproject/epv32_next10_final_board' -CredentialPath 'D:/原工程目录/04_本机运行/本机配置/board-ssh.xml'
python -B 03_实验与结果/results/bench/night_road_next10/day10_delivery/verify_board_entries.py --repo $repo --logs 'E:/codexproject/epv32_next10_final_board' --previous-receipt '../02_正式提交/端侧神经网络加速芯片_高校赛道_第二层bias复用与道路三块覆盖复核版_20261207.receipt.json' --out 03_实验与结果/results/bench/night_road_next10/day10_delivery/board_verification.json
```

## 文件

| 文件 | 内容 |
|---|---|
| DECISIONS.md（DECISIONS.md） | 检测、十分类和卷积三项决定 |
| run_board_checks.ps1（run_board_checks.ps1） | 普通图片和道路正常入口实板脚本 |
| verify_board_entries.py（verify_board_entries.py） | 板端分数与预测核验 |
| board_verification.json（board_verification.json） | 普通图片与 7 个道路请求结果 |
| board/image.log（board/image.log） | 普通图片原始日志 |
| board/road（board/road/） | 7 个道路请求原始日志 |
| package_receipt_prefinal.json（package_receipt_prefinal.json） | 20 项固件重建与包内容核验 |

最终 ZIP 的哈希、字节数和完整重建回执随包存放在 `02_正式提交/端侧神经网络加速芯片_高校赛道_未来十天研发复核版_20261207.receipt.json`。
