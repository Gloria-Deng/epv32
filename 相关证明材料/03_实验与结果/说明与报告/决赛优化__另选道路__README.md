# 另选夜间道路片段

**12 段、36 帧用于评估，另外 4 段、12 帧保留原图和排除原因。** 最终继续使用 1.24 倍取景。

48 帧原图（frames/）　选取顺序与来源（选图.csv）　用于比较的图像（独立评估清单.csv）　用于比较的车辆标注（独立车辆标注.csv）　排除说明（未进入比较.csv）　逐帧结果（../../../results/finals/experience/context/other_frames.csv）　逐目标结果（../../../results/finals/experience/context/other_targets.csv）

**选取方法**　来源为 BDD100K 多目标跟踪数据说明（https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst）及 BDD100K-MOT 数据文件（https://huggingface.co/datasets/dronefreak/BDD100K-MOT）。从原有道路序列清单（../../../results/bench/night_road_next10/day13_independent_sequences/bdd_mot_all_sequence_audit.csv）筛夜间且无已知选用文件的序列。再按视频编号前八位排除项目已有开发和评估名单。优先选取可检查的三连帧，每个前缀只用一条序列。

- 卡车组挑选连续三帧都有同一标注编号且未截断、每帧标注框面积至少 1,024 像素的目标，优先三帧中最小框面积更大的组合。10 个序列共 30 帧，按目标轨迹另算 10 条。
- 无车备选要求连续三帧没有车辆标注，优先靠近序列中段。6 个备选中，4 个因隧道暗部、远车灯、疑似车体或模糊未纳入。其余 2 个序列共 6 帧用来观察误报。
- 先在原有 28 段、84 帧上比较五种取景。另选组仅复核原值 1.24 和候选 1.36。每段三张相邻图都留在同一组。按整段和按帧统计分别给出。

**结果**　自动定位没有选中符合重叠要求的目标卡车。给定人工标注框，卡车认对由 2/30 变为 7/30，按轨迹从 2/10 变为 3/10。自动流程里原有汽车从 13 帧减少至 10 帧，无车误报都为 1/6。人工框结果只能说明给定位置时的分类能力。

**复算**　在解压副本根目录，`$root` 指向工作区的 复现与实验，`$dest` 是新输出目录。先计算开发部分，第二条读取第一条生成的选取结果。使用计算机整数模型，所列耗时不含整套板端请求。

~~~powershell
$otherRoad = Join-Path $root '决赛优化/另选道路'
python 02_验证与工具/tools/finals_context.py $root --out "$dest/context"
python 02_验证与工具/tools/finals_context.py $root --out "$dest/context" --other $otherRoad
~~~

从压缩包另行复算的六份表（../解压复核/context/）与逐项核对（../解压复核/道路逐项核对.txt）均在开发复现区域。
