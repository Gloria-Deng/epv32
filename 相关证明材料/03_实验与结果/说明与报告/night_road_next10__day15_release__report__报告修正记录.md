# 第 15 天参赛报告修正记录

## 2026-12-11 工程复现修订

参赛 Word 摘要经 Microsoft Word 统计为 206 字。第 5.4 节引用同固件、同输入的位流对照，把 1,728 周期的收益归到 36 项只读权重缓冲。仿真显示 432 次命中各省 4 周期。常驻固件负责将权重放在缓冲可用的只读地址范围，普通文件的电脑准备耗时详见第 5.5 节。[实板逐次结果](../../day13_board_validation/board_runs.csv) · [仿真读数](../../day12_conv2_weight_buffer/README.md) · [计时复跑](../timing/README.md)

从包的解压根目录执行。报告内容核对依赖 `python-docx` 和 PyMuPDF，本次用 PyMuPDF 1.27.2.3。程序用项目的排版工具临时生成 Word，比较正文、表格和插图，再与随包 PDF 的正文和表格文字核对。两种解压方式均可直接核对。若误放旧 PDF，程序报告 PDF 内容与当前 Word 不符。若 Markdown 单独改过，程序报告 Word 尚未同步。

```powershell
python -X utf8 -B 02_验证与工具/flow/verify_docx.py
python -X utf8 -B 03_实验与结果/results/bench/night_road_next10/day15_release/report/verify_report_fix.py
```

[参赛 Word](../../../../../../../技术文档/参赛项目设计报告.docx)

日期：2026-12-08

## 修改范围

本次只修改：

- `01_项目源库_整合版/docs/参赛项目设计报告.md`
- `01_项目源库_整合版/docs/参赛项目设计报告.docx`
- `01_项目源库_整合版/results/bench/night_road_next10/day15_release/report/` 下的原稿备份、提取文字、解包文件和校验输出

没有修改代码、根 README 或其他代理文件。

## 实际生成来源

项目已有生成器 `01_项目源库_整合版/flow/build_docx.py`。它把 `docs/参赛项目设计报告.md` 作为唯一正文来源，只从官方模板读取封面文字，不在脚本内嵌报告数字。因此本次修改 Markdown 后直接运行该生成器，没有修改生成器代码。

修改前用同一生成器生成临时 docx，pandoc 提取文字与原 docx 的 SHA-256 完全相同，确认该脚本就是当前 docx 的实际生成来源。

## 修正位置

| 文件位置 | 修正内容 |
|---|---|
| Markdown 第 12 行，项目摘要 | 保留道路修正数字；分列旧版 23,645 张平均 36,511.5793、P95 36,516，新版同输入大样本平均 34,783.5793、中位 34,784、P95 34,788，以及 12 图整请求中位 23.96585 ms、P95 27.16230 ms；写入电脑准备、定位、板端请求和芯片计算中位耗时；明确下一项优先复用连接和图像准备 |
| Markdown 第 220–228 行，5.4 旧版周期表 | 保留“20 寄存器 bias 复用版（权重缓冲前）”表题和旧版平均周期，23,645 张仍为 12,863 正确、36,511.5793 周期 |
| Markdown 第 230 行，5.4 第 14 天同输入周期 | 保留 current12 常驻 34,786、current12 独立 34,776、current10 常驻 21,303 的单图周期，不与新版大样本平均混用 |
| Markdown 第 232 行，5.4 第 15 天同输入大样本复测 | 写入同一 `all_sources.npz`、23,645 张、12×12 单遍、新夜间常驻结果：12,863 正确、逐图十分数零差异、平均 34,783.5793、中位 34,784、P95 34,788；旧版平均 36,511.5793、P95 36,516；逐图少 1,728 周期（4.73%）；conv2 17,407 对旧版 19,135；64 张旧/新独立配对每张少 1,728、分数零差异；1,728 周期约 57.0 μs |
| Markdown 第 234 行，5.4 第 15 天 12 图整请求计时 | 写入 12 张 NAT 图每档 5 次、共 60 次连续请求：新常驻整请求中位 23.96585 ms、P95 27.16230 ms；电脑准备 19.41895 ms，其中定位 10.20845 ms；板端请求 4.34955 ms；芯片计算 1.14794 ms；首次请求 40.0716 ms 含固件加载、连接 27.4546 s，不纳入中位；旧独立整请求中位 25.1762 ms，但两档分时且 Vivado 并行，不能把差全归因于芯片 |
| Markdown 第 236 行，5.4 工程交付修正 | 写入普通、批量、道路和 server 统一发布配置，`--base` 与生产 RTL 源路径修复，道路/航拍共享一对一匹配，三种标注顺序零差异，NAT 两档仍各 4/24 |
| Markdown 第 238 行，5.4 三档位流重建 | 写入 Vivado 2026.1 实际重建三档位流，33 ns WNS/WHS 为 +1.366/+0.027、+1.068/+0.021、+1.627/+0.075 ns，资源与第 14 天一致；current12 仿真 18/18、current10 7/7（按现有检查表更正原 19/19）；新位流各 32 张，共 96/96 张十分数、三层周期和整图周期逐图一致 |
| Markdown 第 240 行，5.4 可选多框与局部搜索 | 写入默认单框；原始候选 15/24、有效候选 14/24、前 1/2/3 框覆盖 4/7/10、认对 2/5/6、旧中心优先单框 4/24；局部搜索 5 帧、20 次前向、约 882 ms、新增认对 0、新增无车误报 0，因此不默认启用 |
| Markdown 第 246 行，5.4 第 15 天新增夜间序列复核 | 写入候选 9 序列/20 帧/50 框，接受 8 序列/18 帧/37 框（35 汽车、1 公交、1 卡车），N05007 因背景停放汽车整序列拒绝、13 框拒绝；冻结开发与独立序列及零交集；逐帧重算接受 10 张有车、8 张无车；道路负序列仅 N04042，目标 5 个缺 4 个；补扫 80 片段、264 帧后零新增，明确不能估计跨场景误报 |
| Markdown 第 242 行，5.4 道路结果 | 保留正确原图框下的 20/333、5/225、34/333、10/225，以及 74 个夜间开发目标的 9/5/0；保留正式 YOLOX-Nano、正式十分类和 0.76 搜索区 |
| Markdown 第 248 行，5.5 风险与后续验证 | 保留第 15 天已测范围、旧独立对比限制、首次请求与连接排除规则，以及优先复用连接和图像准备、不先改 8×8 卷积的后续方向 |
| 对应 docx | 由上述 Markdown 重新生成，摘要、正文和表格同步更新 |

## 数字来源

| 数据 | 一手记录 |
|---|---|
| 正确原图框紧裁 20/333，夜间 5/225；1.24 倍取景 34/333，夜间 10/225 | `03_实验与结果/results/bench/night_road_next10/day5_crop_aspect/README.md` 第 24–33 行 |
| 74 个夜间开发目标中 9 个有合适候选、5 个选中、0 个车型正确 | `03_实验与结果/results/bench/night_road_next10/day2_loss_analysis/README.md` 第 5–9、16–22 行 |
| 第 14 天同输入单图周期 34,786、34,776、21,303 | `03_实验与结果/results/bench/night_road_next10/day14_delivery/DECISIONS.md` 第 7–13 行 |
| 第 15 天 23,645 张同输入大样本复测、64 张独立配对 | `03_实验与结果/results/bench/night_road_next10/day15_release/timing/results/summary.json` |
| 第 15 天 12 张 NAT 图整请求与分阶段耗时 | `03_实验与结果/results/bench/night_road_next10/day15_release/joint_measurement/results/summary.json` |
| 普通、批量、道路和 server 发布配置 | `03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/README.md`、`summary.json` |
| 三档位流重建、时序资源与板端 96/96 | `03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/RESULTS.md`、`verification.json`、`board_validation/summary.json` |
| 道路/航拍评分顺序不变性和 NAT 4/24 | `03_实验与结果/results/bench/night_road_next10/day15_release/scoring/validation_summary.json` |
| 可选多框与局部搜索 | `03_实验与结果/results/bench/night_road_next10/day15_release/multi_object/README.md`、`summary.json` |
| 夜间序列第二人复核、冻结划分与逐帧分类 | `03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences/review_summary.json`、`frames_reviewed.csv` |
| 补扫 80 片段、264 帧、零新增 | `03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences_extra/summary.json` |
| 保留正式道路模型 | `03_实验与结果/results/bench/night_road_next10/day14_delivery/DECISIONS.md` 第 27–33 行 |

## 验证结果

- 项目现有 `02_验证与工具/flow/verify_docx.py`：`DOCX_VERIFY_OK`，核对 458 个 run、25 个标题 run、53 个数字锚，标题层级为 1–3，无加粗 run。
- 本次校验脚本 `verify_report_fix.py`：322/322 项通过。校验直接读取第 15 天 timing、joint_measurement、entry_validation、bitstream_rebuild、scoring、multi_object、night_sequences 和 night_sequences_extra 汇总，并直接重算 `frames_reviewed.csv` 的接受帧为 10 张有车、8 张无车；报告中的周期、耗时、资源、评分、多框、序列和补扫数字均与一手记录一致。
- 旧句 15/333、27/333、夜间 0/225、原图准确紧裁、“夜间 74 个目标没有合适候选”、“尚待实测”、“补扫仍在进行”和“跨场景误报已解决”均不存在。
- docx ZIP 完整性通过，16 个 XML/关系文件全部可解析。与本轮修改前相比，段落数由 179 增至 180，表格仍为 3、图片仍为 9、节仍为 1，没有重排报告结构。
- LibreOffice 实际打开 docx 并导出 PDF 成功，PDF 为 1,017,951 字节。
- pandoc 提取文字和解包后的 `word/document.xml` 均包含第 15 天关键句与数字。

校验输出见 `report_fix_checks.json`、`report_fix_checks.txt`、`report_fix_verify_docx.txt`、`report_fix_libreoffice_open.txt`、`report_fix_final_docx.txt` 和 `report_fix_night_scan_final_unpacked/`。

## 已测范围与限制

- 旧版大样本：23,645 张，平均 36,511.5793 周期，P95 36,516。
- 新版同输入大样本：同一 23,645 张、12×12 单遍、新夜间常驻，平均 34,783.5793 周期，中位 34,784，P95 34,788。
- 12 图整请求：新夜间常驻中位 23.96585 ms，P95 27.16230 ms。该结果只代表这 12 张 NAT 图和本次连续请求策略。
- 旧夜间独立整请求中位 25.1762 ms。两档分时运行且 Vivado 并行，因此只报告实测值，不把整请求差全归因于芯片。
- 首次请求 40.0716 ms 含固件加载，连接耗时 27.4546 s，不纳入连续请求中位。
- 1,728 周期在 30.303 MHz 下约为 57.0 μs。整请求主要耗在电脑定位和准备，下一项优先复用连接和图像准备，不先改 8×8 卷积。

## 最终文件

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `docs/参赛项目设计报告.md` | 33,909 | `0318BE9B090EBE55665319CE093325C965545CB50B1B0F053F2A0774680C7D41` |
| `docs/参赛项目设计报告.docx` | 512,394 | `CE875D54712D34761442586DF696B16B086BDC7390379BF29207605F068A9CA1` |

## 第 18 天发布修正

日期：2026-12-09

- 第 5.6 节按配置重写冻结 BDD 成绩：正式定位＋正式十分类报车 7/16，候选整数规则报车 5/16，两种配置卡车轨迹均为 0/22；正式组合选中且车型正确 2/105。检查程序直接从 `per_image_unique.csv`、`integer_rule_per_image.csv` 和对应逐目标表取数，不再要求出现“只报 5/16”。
- 第 5.5 节改为每档 60 次、三档共 180 次；摘要把芯片计算占比限定到实际测过的 12 张 NAT 连续请求。
- 同版本性能按有效框数分组，分类次数单独列出。归档四轮与本次四轮均为 7 图 28 对整图回退、0 对有效单框、2 图 8 对两框、3 图 12 对三框，每侧 80 次分类、48 次定位。连续不同图的 10 对有效单框与 14 对回退分开，关键词切换只作功能记录。
- 发布命令显式使用普通两轮、多框四轮；测量、分析、可读汇总和五种普通入口日志核对共用同一个新目录。`run_board_outputs.ps1` 的位流路径改为工程内绝对路径，从工作区根目录启动也能找到文件。

一手道路成绩见 `report_fix_road_attribution.json`。两组四轮逐请求记录分别保存在 `request_optimization/results_day17_four_round/` 和 `request_optimization/results_day18_four_round/`，可读表由随包交付的 `request_optimization/summarize_performance.py` 生成。

验证结果：

- `02_验证与工具/flow/verify_docx.py`：`DOCX_VERIFY_OK`，384 个 run、27 个标题 run、无加粗，标题层级 1–3。
- `verify_report_fix.py`：416/416 项通过；Markdown 与 Word 五节汉字数依次为 205、849、2,776、592、1,463，两版逐节相同。工程 Word 字数口径为 1,986，未超过 2,000。
- 原归档四轮重算：两框整请求配对中位 -1.40640 ms、8/8 更快，三框 -2.87075 ms、12/12 更快。
- 本次显式四轮重算：两框 -1.44810 ms、6/8 更快，三框 -2.77245 ms、11/12 更快。
- 按发布命令重新上板：242 行、48 对、96 次多框请求，每侧 80 次分类、48 次定位，全部输出一致；本次两框 -1.60995 ms、7/8 更快，三框 -2.75265 ms、11/12 更快，符合毫秒数随运行变化的预期。
- 五种普通入口主机输出检查通过；实板日志按显式 `--logs` 与 `--out` 核对。

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `docs/参赛项目设计报告.md` | 27,764 | `4E216E55D3663A019391BBDCAFA686030CCD11A0ECF3027AE169F0F02EFE7181` |
| `docs/参赛项目设计报告.docx` | 509,435 | `14E249825F8821111A6F3372BCEDCB380E8FB51E3839B5457E9C3BDEF52A6813` |
| `docs/附件A_缺陷与门禁台账.md` | 108,427 | `14BE0770520F2677B13E598332AEAC8D62471DC7F21F4865C82A3D132B9B86BC` |
