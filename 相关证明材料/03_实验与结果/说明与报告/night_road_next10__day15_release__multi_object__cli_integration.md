# 正式入口多框输出说明

正式入口已交付 `--road-max-objects 1/2/3`，默认 1。单框继续调用 `RoadPreparation.prepare`，多框调用 `prepare_objects`。同一张图只解码、定位一次，再分别取景和量化；无合格候选时返回一个整图回退项，状态为 `not_located`，最终报车数为 0。

```powershell
./02_验证与工具/tools/run_shared_inference.ps1 -HighResolution -SinglePass `
  -OverlayDirectory 03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz `
  -RoadFraming Aerial -RoadOutput Located -RoadMaxObjects 3 `
  -InputPath 03_开发复现/航拍样本/final_images/00967_NAT2021_test_N01008_0_t0000.jpg
```

`road.selected_box` 统一为五项：归一化中心 x、y，宽、高和定位置信度。`road.selected_box_pixels` 保持原图像素坐标四项。多框按置信度排序，单框保持中心优先，因此两种模式可以选到不同几何框，不要求逐项相同。

多框默认使用 `--road-submit batch`，在同一连接上按对象顺序提交全部裁剪；`--road-submit sequential` 逐框等待板端返回。批量命令携带图像模型名，关键词推理后会自动切回图像固件。每框保留十分数、预测、道路状态、框坐标和置信度，汇总记录分类次数与整请求耗时。

相同编码图片立即重复查询时，入口复用上一张图的原始定位候选；连续不同图片仍逐张定位。取景配置或定位器变化会重新计算。解码缓存和候选缓存都只保留最后一张图片。
