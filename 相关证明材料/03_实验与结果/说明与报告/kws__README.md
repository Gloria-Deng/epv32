# bench/kws

关键词识别基准与模型归档。

- 基准与模型：benchmark.json、model_card.json、smoke_metrics.json、quant.json、quantized.npz、weights.bin、samples.bin、layer_outputs.npz。
- 自动调块与回放：autotile.json、autotile_check.json、replay_frame.bin、replay_frame.json、vmac4_reference_check.txt、vmac_accumulator_probe.json。
- 对比与子目录：wuzhen_50487971_temporal_comparison.json；samples/ 保存示例语音，continuous_*、conversation_*、wuzhen_* 子目录保存连续语音、噪声、对话和不同校准版测量结果。
