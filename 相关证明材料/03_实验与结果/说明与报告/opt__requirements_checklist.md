# EPV32 全方向规格—产物验收清单

> 本文件由 `02_验证与工具/tools/verify_full_prompt.py --write` 的真实只读审计结果生成。
> PASS 只表示当前工作树存在可核证据；FAIL 表示自动项尚未闭环；MANUAL 必须由用户本人完成，禁止伪造。

## 总结

- 检查项：42
- PASS：14
- FAIL：24
- MANUAL：4
- 自动项总判决：`BLOCKED`

## 逐项映射

| Wave | 要求 | 状态 | 证据 |
|---|---|---|---|
| Wave0 | baseline_v2 归档且源码哈希为当前代 | **FAIL** | `03_实验与结果/results/opt/baseline_v2.json` |
| Wave1-A | EPV 指令级 ISS 差分 17/17 | **PASS** | `03_实验与结果/results/isco_probe/epv.json` |
| Wave1-A | 随机差分至少 50 个程序/种子且 corner 完成 | **FAIL** | `programs=13`<br>`archive=03_实验与结果/results/rand_trace/summary.json`<br>`source_current=False` |
| Wave1-A | EPV_ENABLE=0 软件 Trap 回退与硬件逐字节一致 | **FAIL** | `03_实验与结果/results/sim/epv_fallback.json` |
| Wave1-A | RVFI 包装与 17 指令形式检查模板存在 | **FAIL** | `01_设计源码/rtl/formal/epv32_rvfi.v`<br>`01_设计源码/rtl/formal/rvfi_epv_insn_check.sv` |
| Wave1-A | 关键 EPV 算术性质有真实形式证明归档 | **PASS** | `03_实验与结果/results/opt/verify/formal_summary.json` |
| Wave1-B | Kernel 至少 A/B/C/D 四臂消融与最佳模板 | **FAIL** | `summary=03_实验与结果/results/opt/kernel/summary.json`<br>`ablation=03_实验与结果/results/opt/kernel/ablation.json`<br>`all_arms_current=False` |
| Wave1-B | TinyMaix TM_ARCH_EPV 后端与 PR 草案 | **FAIL** | `01_设计源码/sw/tinymaix_epv/arch_epv.h`<br>`docs/refs/tinymaix_pr_draft.md` |
| Wave1-C | DSP-neutral DSE 至少三臂真实 Pareto | **FAIL** | `archive=03_实验与结果/results/opt/dse/summary.json`<br>`arms=0` |
| Wave1-C | 0-DSP 三值/低比特指令实现并过编码一致性 | **PASS** | `01_设计源码/rtl/epv32_defs.vh`<br>`01_设计源码/sw/inc/epv32_hw.h`<br>`02_验证与工具/tb/golden/epv_iss.py` |
| Wave1-C | EPV Profile CSR 0x7C1..0x7C5 已实现 | **PASS** | `01_设计源码/rtl/epv32_csr.v` |
| Wave1-C | i_gpr2 已用于架构可见步长/2D 访存 | **FAIL** | `01_设计源码/rtl/epv32_epv.v` |
| Wave1-C | 25 级关键路径优化有配对正确性与真实 P&R 墙钟对照 | **FAIL** | `archive=03_实验与结果/results/opt/timing/summary.json`<br>`fmax_after_mhz=None`<br>`wallclock_after_us=None` |
| Wave1-D | 功耗采集工具存在且未测数据保持 null/false | **FAIL** | `02_验证与工具/tools/power_reading.py`<br>`03_实验与结果/results/bench/power/reading.json` |
| Wave1-D | 32x32 视觉分类有真实模型/合成标记与在环归档 | **FAIL** |  |
| Wave1-D | NICE/CFU 跨核桥与仿真证据 | **FAIL** | `01_设计源码/rtl/bridge/epv_nice_bridge.v`<br>`01_设计源码/rtl/bridge/epv_cfu_bridge.v` |
| Wave2-A | AutoTile CIFAR/KWS 逐位一致且门 PASS | **PASS** | `03_实验与结果/results/opt/autotile/run.json` |
| Wave2-A | AutoTile 支持 Conv/Depthwise/Conv1D/FC/ReLU/Pool 与负向测试 | **FAIL** | `02_验证与工具/tools/autotile/__init__.py`<br>`02_验证与工具/tools/autotile/__main__.py`<br>`02_验证与工具/tools/autotile/bench.py`<br>`02_验证与工具/tools/autotile/cli.py`<br>`02_验证与工具/tools/autotile/codegen.py`<br>`02_验证与工具/tools/autotile/gate.py`<br>`02_验证与工具/tools/autotile/ir.py`<br>`02_验证与工具/tools/autotile/parser.py`<br>`02_验证与工具/tools/autotile/reference.py`<br>`02_验证与工具/tools/autotile/regalloc.py`<br>`02_验证与工具/tools/autotile/run.py`<br>`02_验证与工具/tools/autotile/runner.py`<br>`02_验证与工具/tools/autotile/search.py` |
| Wave2-A | AutoTile 负向测试覆盖溢出/非法 shift/尾留白且 ONNX 缺依赖明确报错 | **PASS** | `02_验证与工具/tools/autotile/tests/test_autotile.py` |
| Wave2-B | LiteOS-M BSP 与 mstatus.XS 惰性切换实测 | **FAIL** | `01_设计源码/sw/os/liteos_m_epv/`<br>`03_实验与结果/results/bench/liteosm.json` |
| Wave2-B | 离线 KWS 数据/量化/导出/回放闭环 | **PASS** | `03_实验与结果/results/bench/kws/benchmark.json`<br>`03_实验与结果/results/bench/kws/model_card.json` |
| Wave2-B | KWS 全量训练/精度未做时明确保持 null | **PASS** | `top1=None`<br>`training_status=None` |
| Wave2-C | 遥测协议、串口桥和单文件看板存在 | **PASS** | `01_设计源码/sw/demo/telemetry_fmt.h`<br>`02_验证与工具/tools/profiler/live_bridge.py`<br>`02_验证与工具/tools/profiler/dashboard.html` |
| Wave2-C | Profiler 校验/断点续传/零幻觉自测 PASS | **PASS** | `selftest=03_实验与结果/results/profiler/selftest.json`<br>`dashboard=03_实验与结果/results/profiler/dashboard_verification.json`<br>`tests=18`<br>`tamper_status=422` |
| Wave3 | 当前代认证矩阵全绿 | **FAIL** | `archive_head=67b751f6dc2d9224`<br>`current_head=ffeaab5c8899be6f`<br>`n_pass=24` |
| Wave3 | 跨口径在报告/台账中显式分表 | **FAIL** | `docs/参赛项目设计报告.md` |
| Wave3 | 设计报告/README/Demo/PPT 数值溯源门通过 | **FAIL** | `03_实验与结果/results/opt/integration_audit.json` |
| Wave3 | 无未经证据支持的人工完成声明 | **PASS** | `03_实验与结果/results/opt/manual_claims_audit.json` |
| Wave4 | 五节字数与 Word 排版达标 | **FAIL** | `03_实验与结果/results/word_limits.json`<br>`03_实验与结果/results/word_style.json` |
| Wave4 | DOCX/PPTX 由真源重生成且不旧于真源 | **FAIL** | `docs/参赛项目设计报告.docx`<br>`docs/答辩PPT.pptx` |
| Wave4 | 20 分钟总决赛 PPT 节奏有逐页计时且总长不超限 | **FAIL** | `archive=03_实验与结果/results/ppt/timing.json`<br>`total_minutes=19.667`<br>`source_current=False` |
| Wave4 | Demo 视频 <=10min/<=100MB 且与当前归档同代 | **FAIL** | `limits=03_实验与结果/results/demo/video_limits.json`<br>`sidecar=03_实验与结果/results/demo/demo_video.json`<br>`snapshot=03_实验与结果/results/demo/09_matrix.txt`<br>`duration_s=511.0`<br>`generation_head=6192d45d963ea0f3`<br>`current_head=ffeaab5c8899be6f` |
| Wave4 | TinyMaix/riscv-formal/OpenHarmony PR 包与真实状态声明 | **FAIL** | `docs/refs/tinymaix_pr_draft.md`<br>`docs/refs/formal_pr_draft.md`<br>`docs/refs/liteos_m_pr_draft.md` |
| Wave4 | 人工验收、功耗、PR、拍摄与HPC授权包存在且保留未测边界 | **PASS** | `demo/人工验收与拍摄清单.md` |
| Wave4 | 提交包 dry-run 与包卫生通过 | **PASS** | `03_实验与结果/results/opt/package_hygiene_audit.json` |
| Manual | 真实 PR/MR URL（尚未提交，不得伪造） | **MANUAL** |  |
| Manual | 物理烧写、LED/UART/按键与 USB 功耗计实测 | **MANUAL** |  |
| Manual | 真人出镜、实物分析仪拍摄与现场答辩 | **MANUAL** |  |
| Manual | 远程 HPC 全量 KWS/32x32 训练授权 | **MANUAL** |  |

## 人工边界

真实 PR/MR、物理烧写、USB 功耗计、真人出镜、远程 HPC 训练授权和现场答辩不属于可自动伪造的完成项。
在用户完成并提供真实链接/读数/录像前，它们始终保持 MANUAL。
