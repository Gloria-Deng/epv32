# EPV32 演示

- [默认图片上传版](pynq_z2/README.md)提供双击打开、板卡连接和逐层对照的操作说明。
- [PYNQ-Z2 现场运行](../flow/pynq_z2/README.md)提供构建、上传和 SSH 指令。
- [演示视频](../results/demo/demo_video.mp4)回放 PYNQ-Z2 实板输出、仿真数据和 Vivado 布局布线结果。
- [讲稿](演示脚本与讲稿.md)按视频场景顺序安排，可供现场讲解或后续录制。
- [现场操作与拍摄清单](人工验收与拍摄清单.md)用于安排板卡和录制画面。

在项目根目录执行：

```bash
python flow/make_demo_video.py          # 生成带合成解说的回放
python flow/make_demo_video.py --dry    # 查看分段时长
bash flow/demo.sh --check              # 回读成片并核对数据
```

需要无声字幕版时传入 `--no-audio`。Windows PowerShell 可直接用 `python flow/check_demo_artifacts.py` 核对成片。
