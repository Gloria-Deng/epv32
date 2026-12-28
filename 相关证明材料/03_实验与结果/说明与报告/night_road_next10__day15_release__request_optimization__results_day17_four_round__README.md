# 第 17 天归档四轮测量

`per_request.csv` 来自工作区 `03_开发复现/第17天交付验收_20261208/本次回执/性能复测/per_request.csv`，共 242 行。普通负载两轮、多框四轮，多框为 48 对、96 次请求，每侧 80 次分类、48 次定位。

`paired_analysis.json` 由本目录上级的 `analyze_requests.py` 从 `per_request.csv` 重算，`性能汇总.md` 与 `性能汇总.csv` 由同目录上级的 `summarize_performance.py` 生成，两个程序均随工程包交付。有效框数按 `signature[].selected_box_pixels` 统计，分类次数单独列出；同图立即重复按 `repeat_index` 分列首次与第二次。
