#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only completion audit for the full EPV32 multi-Agent prompt.

This is intentionally broader than verify_optimization_goal.py: every named
Wave deliverable is mapped to a concrete file/archive/test.  MANUAL items are
reported separately and never converted into PASS.
"""
from __future__ import print_function
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from check_manual_claims import pynq_report

ROOT = Path(__file__).resolve().parent.parent
ROWS = []


def sha(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(rel):
    p = ROOT / rel
    if not p.is_file():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def text(rel):
    p = ROOT / rel
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def add(wave, requirement, ok, evidence, manual=False, note=""):
    ROWS.append({"wave": wave, "requirement": requirement,
                 "status": "MANUAL" if manual else ("PASS" if ok else "FAIL"),
                 "evidence": evidence, "note": note})


def globs(pattern):
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                  for p in ROOT.glob(pattern) if p.is_file())


def audit():
    ROWS[:] = []
    core = sha("rtl/epv32_core.v") or ""
    base = load("results/opt/baseline_v2.json")
    add("Wave0", "baseline_v2 归档且源码哈希为当前代",
        base.get("source_sha256_head") == core[:16] and bool(base.get("control_arm_anchors")),
        "results/opt/baseline_v2.json")
    board_report = pynq_report(ROOT)

    epv = load("results/isco_probe/epv.json")
    add("Wave1-A", "所有 EPV 指令完成 ISS 差分对照",
        epv.get("epv_instructions_seen", 0) > 0
        and epv.get("epv_instructions_seen") == epv.get("epv_instructions_total")
        and epv.get("epv_never_compared") == []
        and epv.get("all_agree") is True,
        "results/isco_probe/epv.json")
    rd = load("results/rand_trace/summary.json")
    add("Wave1-A", "随机差分至少 50 个程序/种子且 corner 完成",
        int(rd.get("programs", 0) or 0) >= 50 and rd.get("all_agree") is True
        and all(x.get("iss_stop") != "max_steps" for x in rd.get("rows", []) if x.get("kind") == "corner")
        and rd.get("sources", {}).get("rtl_sha256", {}).get("epv32_core.v") == core,
        {"programs": rd.get("programs"), "archive": "results/rand_trace/summary.json",
         "source_current": rd.get("sources", {}).get("rtl_sha256", {}).get("epv32_core.v") == core})
    fb = load("results/sim/epv_fallback.json")
    add("Wave1-A", "EPV_ENABLE=0 软件 Trap 回退与硬件逐字节一致",
        fb.get("verdict") == "PASS" and fb.get("mismatches") == 0
        and fb.get("same_elf") is True and int(fb.get("instructions_covered", 0) or 0) == 17,
        "results/sim/epv_fallback.json")
    add("Wave1-A", "RVFI 包装与 17 指令形式检查模板存在",
        (ROOT / "rtl/formal/epv32_rvfi.v").is_file()
        and (ROOT / "rtl/formal/rvfi_epv_insn_check.sv").is_file(),
        ["rtl/formal/epv32_rvfi.v", "rtl/formal/rvfi_epv_insn_check.sv"])
    formal = load("results/opt/verify/formal_summary.json")
    add("Wave1-A", "关键 EPV 算术性质有真实形式证明归档",
        formal.get("all_proved") is True,
        "results/opt/verify/formal_summary.json")

    ks = load("results/opt/kernel/summary.json")
    ka = load("results/opt/kernel/ablation.json")
    add("Wave1-B", "Kernel 至少 A/B/C/D 四臂消融与最佳模板",
        int(ks.get("n_pass", 0) or 0) >= 4 and ka.get("all_arms_current") is True
        and (ROOT / "sw/bench/epv_conv_kernel.h").is_file(),
        {"summary": "results/opt/kernel/summary.json", "ablation": "results/opt/kernel/ablation.json",
         "all_arms_current": ka.get("all_arms_current")})
    add("Wave1-B", "TinyMaix TM_ARCH_EPV 后端与 PR 草案",
        (ROOT / "sw/tinymaix_epv/arch_epv.h").is_file()
        and (ROOT / "docs/refs/tinymaix_pr_draft.md").is_file(),
        ["sw/tinymaix_epv/arch_epv.h", "docs/refs/tinymaix_pr_draft.md"])

    add("Wave1-C", "0-DSP 三值/低比特指令实现并过编码一致性",
        "VDOT2T" in text("rtl/epv32_defs.vh") and "VDOT2T" in text("sw/inc/epv32_hw.h")
        and "VDOT2T" in text("tb/golden/epv_iss.py"),
        ["rtl/epv32_defs.vh", "sw/inc/epv32_hw.h", "tb/golden/epv_iss.py"])
    csr = text("rtl/epv32_csr.v")
    add("Wave1-C", "EPV Profile CSR 0x7C1..0x7C5 已实现",
        all(x in csr for x in ("12'h7C1", "12'h7C2", "12'h7C3", "12'h7C4", "12'h7C5")),
        "rtl/epv32_csr.v")
    add("Wave1-C", "i_gpr2 已用于架构可见步长/2D 访存",
        "i_gpr2" in text("rtl/epv32_epv.v") and "_unused_ok = &{1'b0, i_gpr2" not in text("rtl/epv32_epv.v"),
        "rtl/epv32_epv.v")
    add("Wave1-D", "PYNQ-Z2 三种推理模式通过实板验证",
        board_report is not None,
        board_report.relative_to(ROOT).as_posix() if board_report else None)
    add("Wave1-D", "32x32 视觉分类有真实模型/合成标记与在环归档",
        bool(globs("results/bench/*32x32*.json")) or bool(globs("results/bench/cifar32/**/*.json")),
        globs("results/bench/*32x32*.json") + globs("results/bench/cifar32/**/*.json"))
    add("Wave1-D", "NICE/CFU 跨核桥与仿真证据",
        (ROOT / "rtl/bridge/epv_nice_bridge.v").is_file()
        and (ROOT / "rtl/bridge/epv_cfu_bridge.v").is_file()
        and bool(globs("results/sim/*bridge*.json")),
        ["rtl/bridge/epv_nice_bridge.v", "rtl/bridge/epv_cfu_bridge.v"] + globs("results/sim/*bridge*.json"))

    at = load("results/opt/autotile/run.json")
    add("Wave2-A", "AutoTile CIFAR/KWS 逐位一致且门 PASS",
        at.get("gate") == "PASS" and at.get("correctness", {}).get("cifar", {}).get("status") == "PASS"
        and at.get("correctness", {}).get("kws", {}).get("status") == "PASS",
        "results/opt/autotile/run.json")
    add("Wave2-A", "AutoTile 支持 Conv/Depthwise/Conv1D/FC/ReLU/Pool 与负向测试",
        all(x in " ".join(text(p) for p in globs("tools/autotile/*.py")) for x in ("Conv1D", "Depthwise", "MaxPool", "FC")),
        globs("tools/autotile/*.py"))
    at_tests = text("tools/autotile/tests/test_autotile.py")
    add("Wave2-A", "AutoTile 负向测试覆盖溢出/非法 shift/尾留白且 ONNX 缺依赖明确报错",
        all(x in at_tests for x in ("spill", "shift", "tail"))
        and "DEPENDENCY_MISSING" in " ".join(text(p) for p in globs("tools/autotile/*.py")),
        "tools/autotile/tests/test_autotile.py")

    lite = load("results/bench/liteosm.json")
    add("Wave2-B", "LiteOS-M BSP 与 mstatus.XS 惰性切换实测",
        (ROOT / "sw/os/liteos_m_epv").is_dir() and lite.get("verdict") == "PASS"
        and lite.get("lazy", {}).get("bit_exact") is True,
        ["sw/os/liteos_m_epv/", "results/bench/liteosm.json"])
    kws = load("results/bench/kws/benchmark.json")
    add("Wave2-B", "离线 KWS 数据/量化/导出/回放闭环",
        kws.get("verdict") == "PASS" and (ROOT / "results/bench/kws/model_card.json").is_file(),
        ["results/bench/kws/benchmark.json", "results/bench/kws/model_card.json"])
    add("Wave2-B", "KWS 全量训练/精度未做时明确保持 null",
        kws.get("top1") is None or kws.get("training_status") in ("demo", "synthetic", "not_trained"),
        {"top1": kws.get("top1"), "training_status": kws.get("training_status")})

    add("Wave2-C", "遥测协议、串口桥和单文件看板存在",
        (ROOT / "sw/demo/telemetry_fmt.h").is_file()
        and (ROOT / "tools/profiler/live_bridge.py").is_file()
        and (ROOT / "tools/profiler/dashboard.html").is_file(),
        ["sw/demo/telemetry_fmt.h", "tools/profiler/live_bridge.py", "tools/profiler/dashboard.html"])
    prof = load("results/profiler/selftest.json")
    dash = load("results/profiler/dashboard_verification.json")
    add("Wave2-C", "Profiler 校验/断点续传/零幻觉自测 PASS",
        prof.get("ok") is True and int(prof.get("tests", 0) or 0) >= 18
        and prof.get("failures") == []
        and "zero-metric omission" in prof.get("covers", [])
        and "path+sha256 provenance" in prof.get("covers", [])
        and dash.get("tamper_test", {}).get("api_status") == 422
        and dash.get("tamper_test", {}).get("all_canvas_alpha_pixels_after_clear") == 0,
        {"selftest": "results/profiler/selftest.json", "dashboard": "results/profiler/dashboard_verification.json",
         "tests": prof.get("tests"), "tamper_status": dash.get("tamper_test", {}).get("api_status")})

    m = load("results/matrix.json")
    add("Wave3", "当前代认证矩阵全绿",
        m.get("all_green") is True and m.get("rtl_sha256_head") == core[:16],
        {"archive_head": m.get("rtl_sha256_head"), "current_head": core[:16], "n_pass": m.get("n_pass")})
    add("Wave3", "跨口径在报告/台账中显式分表",
        all(x in text("docs/参赛项目设计报告.md") for x in ("仿真", "同步", "PYNQ-Z2", "周期")),
        "docs/参赛项目设计报告.md")
    add("Wave3", "设计报告/README/Demo/PPT 数值溯源门通过",
        load("results/opt/integration_audit.json").get("verdict") == "PASS",
        "results/opt/integration_audit.json")
    add("Wave3", "无未经证据支持的人工完成声明",
        load("results/opt/manual_claims_audit.json").get("verdict") == "PASS",
        "results/opt/manual_claims_audit.json")

    add("Wave4", "五节字数与 Word 排版达标",
        load("results/word_limits.json").get("all_within") is True
        and load("results/word_style.json").get("over_word_limit") == 0
        and load("results/word_style.json").get("report_sha256") == sha("docs/参赛项目设计报告.md"),
        ["results/word_limits.json", "results/word_style.json"])
    docx = ROOT / "docs/参赛项目设计报告.docx"
    pptx = ROOT / "docs/答辩PPT.pptx"
    add("Wave4", "DOCX/PPTX 由真源重生成且不旧于真源",
        docx.is_file() and pptx.is_file()
        and docx.stat().st_mtime >= (ROOT / "docs/参赛项目设计报告.md").stat().st_mtime
        and pptx.stat().st_mtime >= (ROOT / "flow/build_ppt.py").stat().st_mtime,
        ["docs/参赛项目设计报告.docx", "docs/答辩PPT.pptx"])
    ppt_timing = load("results/ppt/timing.json")
    add("Wave4", "20 分钟总决赛 PPT 节奏有逐页计时且总长不超限",
        isinstance(ppt_timing.get("total_minutes"), (int, float))
        and 0 < ppt_timing.get("total_minutes") <= 20
        and isinstance(ppt_timing.get("slides"), list) and bool(ppt_timing.get("slides"))
        and ppt_timing.get("source_sha256") == sha("docs/答辩PPT.md"),
        {"archive": "results/ppt/timing.json", "total_minutes": ppt_timing.get("total_minutes"),
         "source_current": ppt_timing.get("source_sha256") == sha("docs/答辩PPT.md")})
    dv = load("results/demo/demo_video.json")
    vl = load("results/demo/video_limits.json")
    add("Wave4", "Demo 视频符合时长和体积要求",
        vl.get("verdict") == "PASS" and vl.get("sha256") == sha("results/demo/demo_video.mp4")
        and bool(dv.get("scenes")),
        {"limits": "results/demo/video_limits.json", "sidecar": "results/demo/demo_video.json",
         "duration_s": vl.get("duration_s")})
    add("Wave4", "TinyMaix/riscv-formal/OpenHarmony PR 包与真实状态声明",
        all((ROOT / p).is_file() for p in
            ("docs/refs/tinymaix_pr_draft.md", "docs/refs/formal_pr_draft.md", "docs/refs/liteos_m_pr_draft.md")),
        ["docs/refs/tinymaix_pr_draft.md", "docs/refs/formal_pr_draft.md", "docs/refs/liteos_m_pr_draft.md"])
    add("Wave4", "人工验收、功耗、PR、拍摄与HPC授权包存在且保留未测边界",
        (ROOT / "demo/人工验收与拍摄清单.md").is_file()
        and "未烧写" in text("demo/人工验收与拍摄清单.md")
        and "measured" in text("demo/人工验收与拍摄清单.md")
        and "09:40–10:00" in text("demo/人工验收与拍摄清单.md"),
        "demo/人工验收与拍摄清单.md")
    add("Wave4", "提交包 dry-run 与包卫生通过",
        load("results/opt/package_hygiene_audit.json").get("submission_dry_run", {}).get("problems") == 0,
        "results/opt/package_hygiene_audit.json")

    add("Manual", "真实 PR/MR URL（尚未提交，不得伪造）", False, [], manual=True,
        note="需要用户本人账号提交；包内只允许 PR draft/patch")
    add("Manual", "PYNQ-Z2 实板功耗测量", False, [], manual=True)
    add("Manual", "真人出镜、实物分析仪拍摄与现场答辩", False, [], manual=True,
        note="需要本人录制和现场展示")
    add("Manual", "远程 HPC 全量 KWS/32x32 训练授权", False, [], manual=True,
        note="本机不得启动重型训练")
    failed = sum(r["status"] == "FAIL" for r in ROWS)
    manual = sum(r["status"] == "MANUAL" for r in ROWS)
    return {"schema": "epv32.full_prompt_audit.v1", "all_pass": failed == 0,
            "failed": failed, "manual": manual, "checks": len(ROWS), "rows": ROWS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = audit()
    if args.write:
        p = ROOT / "results/opt/full_prompt_audit.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
