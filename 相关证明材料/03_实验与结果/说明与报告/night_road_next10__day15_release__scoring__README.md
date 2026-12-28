# 道路与航拍统一评分核对

共享实现位于 `02_验证与工具/tools/vehicle_matching.py`。道路按图像编号、组合和标注编号关联 IoU；航拍显式使用 `xywh` 选框，先做一对一几何匹配，再判断车型。并列时按输出编号和标注编号稳定排序。

## 核对结果

- 第 13 天道路数据 152 条逐图、624 条逐目标结果逐字段复现，四组合指标与归档一致。
- 标注原序、倒序、按标注编号排序三种读法的逐图归属、IoU 和车型得分差异均为 0，正确轨迹集合一致。
- NAT2021 两配置主机重跑仍各 4/24，24 条逐图和 48 条逐目标与历史主机结果一致；历史板端 48 条逐目标复算也一致。
- 真实 NAT 原图取得 180 个有效候选，5 帧有多候选，4 帧存在多个候选竞争同一标注，全部满足一对一，无输出框或标注重复使用。

逐图、逐框和逐轨迹文件：

- `road_recomputed/per_image_unique.csv`、`road_recomputed/per_target_unique.csv`：道路逐图与逐目标。
- `nat_host/per_image.csv`、`nat_host/per_target.csv`：航拍逐图与逐目标。
- `track_results.csv`：按数据集、配置、来源、官方序列和车辆编号合并的轨迹身份。
- `track_summary.json`：逐轨迹总数、选中轨迹和认对轨迹，汽车与卡车分列。
- `validation_summary.json`：全部顺序不变性和历史复现检查。

复跑：

```powershell
python 03_实验与结果/results/bench/night_road_next10/day15_release/scoring/validate_scoring.py --data-root 03_开发复现/航拍样本/final_images
python 03_实验与结果/results/bench/night_road_next10/day15_release/scoring/build_track_results.py
```

`validate_scoring.py --data-root` 支持干净包只读取冻结 JPG；不传时使用原工作区路径。
