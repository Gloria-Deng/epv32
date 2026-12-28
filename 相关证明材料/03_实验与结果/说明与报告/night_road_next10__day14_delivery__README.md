# 第 14 天研发交付

本目录提供正式 overlay 发布、工程打包、干净解压重建和逐项核对入口。采用决定见 DECISIONS.md（DECISIONS.md）。

## 正式结果

| 入口 | conv2 正式→候选 | 整图正式→候选 | 命中/未命中 |
|---|---:|---:|---:|
| current12 常驻 image10 | 19,135→17,407 | 36,514→34,786 | 432/144 |
| current12 独立 image10 | 19,123→17,395 | 36,504→34,776 | 432/144 |
| current10 常驻 image10 | 10,577→10,001 | 21,879→21,303 | 144/144 |

三个位流均满足 33 ns 约束，板端 48 次推理无错误。current12 常驻 8×8 读取顺序跨组，0 命中、周期不变；current10 独立权重地址不满足缓冲条件，保留无缓存正式位流。

道路统一为一对一归属，四个组合复现第 13 天结果。整数车型规则未通过覆盖和卡车轨迹要求，正式模型保持不变。NAT2021-test 新增 5 序列、12 帧、24 个人工车辆框；实板两配置各 12 次，分数与主机参考一致。生产夜间档道路负样本有效框误报 0/3，普通航拍档 1/3。

## 打包

在源工程根目录执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_delivery/verify_experiments.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_delivery/package_day14.py `
  D:/交付/端侧神经网络加速芯片_高校赛道_第14天研发包_20261208.zip
```

打包程序先写包内 `package_inputs.json`，关包并检查 CRC 后，再写包外 `.receipt.json`。

## 干净解压重建

```powershell
./03_实验与结果/results/bench/night_road_next10/day14_delivery/rebuild_package.ps1 `
  -Archive D:/交付/端侧神经网络加速芯片_高校赛道_第14天研发包_20261208.zip `
  -Unpack E:/codexproject/day14_clean_unpack `
  -Rebuild E:/codexproject/day14_clean_rebuild `
  -UavDataRoot D:/原始工作区/03_开发复现/航拍样本/final_images `
  -CredentialPath D:/原始工作区/04_本机运行/本机配置/board-ssh.xml `
  -RunBoard
```

该命令要求解压目录和重建目录尚不存在，依次执行：

1. 四档各重建图像、十分类、常驻、关键词和连续关键词五个程序，共 20 项，与包内固件逐字节比较。
2. 运行原有 40 项 AutoTile 检查。
3. 核对包内成员、输入清单、包外回执和三项第 14 天汇总。
4. 从重建固件执行 current12 与 current10 常驻/独立仿真，并在 `-RunBoard` 时重跑板端加载、镜像、可写输入和切换。
5. 从包内 CSV 重算统一道路评分。
6. 从指定原图目录重算 NAT2021 主机评估，并核对其帧校验值。

不加 `-RunBoard` 时跳过板端连接，但包内已归档的 48 次芯片推理和 24 次航拍推理仍会核对。干净包不包含原始航拍视频，`-UavDataRoot` 指向冻结 JPG 目录；省略时只核对包内主机评估 CSV。

## 正式 overlay 发布

四档固件重建到同一根目录后执行：

```powershell
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day14_delivery/publish_overlays.py `
  --rebuild-root E:/codexproject/day14_four_tier
```

脚本先核对四档图像、十分类和关键词固件与原归档一致，再更新四档常驻固件，并发布三个范围明确的正式 overlay。每个新目录的 `weight_buffer.json` 记录入口、地址范围、位流和常驻固件校验值。
