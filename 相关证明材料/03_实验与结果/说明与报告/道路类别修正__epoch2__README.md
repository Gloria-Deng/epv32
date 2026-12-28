# 道路类别修正第 2 轮

YOLOX 道路检测器汽车类别修正第 2 轮的模型与评估结果。

- yolox_road_car2.onnx：第 2 轮导出的检测模型。
- export_verification.json：PyTorch 与 ONNX 输出一致性核对结果。
- combinations/：四种定位与分类组合的逐帧、逐目标结果。
- evaluation/：检测候选框与逐目标评估结果。
