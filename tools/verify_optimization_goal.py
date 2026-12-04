#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EPV32 优化目标的独立只读完成度核验器。

判据只读当前工作树与 results/ 归档，不运行工程生成脚本，不修改交付物。
默认打印 JSON；--write 才把同一份结果写到 results/opt/goal_audit.json。
任何 FAIL 都以非零退出；MANUAL 项表示需要用户授权或真人操作，不能伪称已完成。
"""
from __future__ import print_function
import argparse
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from check_manual_claims import pynq_report

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
R = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def check(name, ok, evidence, required=True):
    status = "PASS" if ok else ("FAIL" if required else "MANUAL")
    R.append({"requirement": name, "status": status, "evidence": evidence})


def json_files(pattern):
    out = []
    for p in glob.glob(str(ROOT / pattern), recursive=True):
        try:
            out.append((Path(p), load(p)))
        except Exception:
            pass
    return out


def find_json(pattern, predicate):
    for p, d in json_files(pattern):
        try:
            if predicate(d):
                return p, d
        except Exception:
            pass
    return None, None


def text(path):
    try:
        return (ROOT / path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def current_hashes():
    names = ["rtl/epv32_core.v", "rtl/epv32_epv.v", "rtl/epv32_defs.vh",
             "sw/bench/nn_cifar.c", "sw/bench/nn_bench.c", "sw/bench/nn_net.c"]
    return {n: sha256(ROOT / n) for n in names if (ROOT / n).is_file()}


def audit():
    R.clear()
    hashes = current_hashes()
    core = hashes.get("rtl/epv32_core.v", "")

    # 官方材料与基线
    check("官方赛题真源存在", (ROOT / "赛题/赛题全文.md").is_file(),
          "赛题/赛题全文.md")
    live = [ROOT / "赛题/原始数据/race_detail_id5.json",
            ROOT / "赛题/原始数据/subjects_race5.json",
            ROOT / "赛题/原始数据/home_index.json"]
    check("官方规则已在提交前复核并保存实时载荷",
          all(p.is_file() for p in live)
          and (ROOT / "赛题/官网核对.md").is_file(),
          [rel(p) for p in live] + ["赛题/官网核对.md"])
    bp = ROOT / "results/opt/baseline.json"
    check("优化前基线已归档", bp.is_file(), str(bp.relative_to(ROOT)))
    check("逐项要求清单已建立", (ROOT / "results/opt/requirements_checklist.md").is_file(),
          "results/opt/requirements_checklist.md")

    # 当前代矩阵：不能只认 all_green，必须与当前 RTL 同代。
    mp = ROOT / "results/matrix.json"
    m = load(mp) if mp.is_file() else {}
    matrix_ok = (m.get("all_green") is True and m.get("failed") == 0
                 and m.get("steps") == m.get("n_pass")
                 and str(m.get("rtl_sha256_head", "")) == core[:16])
    check("当前代矩阵 all_green 且哈希匹配", matrix_ok,
          {"started_utc": m.get("started_utc"), "steps": m.get("steps"),
           "n_pass": m.get("n_pass"), "archive_head": m.get("rtl_sha256_head"),
           "current_head": core[:16]})

    # EPV 指令与随机差分。
    ep = load(ROOT / "results/isco_probe/epv.json") if (ROOT / "results/isco_probe/epv.json").is_file() else {}
    epv_ok = (ep.get("epv_instructions_seen", 0) > 0
              and ep.get("epv_instructions_seen") == ep.get("epv_instructions_total")
              and ep.get("epv_never_compared") == []
              and ep.get("all_agree") is True
              and (ep.get("sources") or {}).get("rtl_sha256", {}).get("epv32_core.v") == core)
    check("所有 EPV 指令完成 ISS 差分对照", epv_ok,
          {"seen": ep.get("epv_instructions_seen"),
           "never": ep.get("epv_never_compared"),
           "archive_core": (ep.get("sources") or {}).get("rtl_sha256", {}).get("epv32_core.v"),
           "current_core": core})
    rp = ROOT / "results/rand_trace/summary.json"
    rd = load(rp) if rp.is_file() else {}
    corner = [x for x in rd.get("rows", []) if x.get("kind") == "corner"]
    rand_ok = (rd.get("all_agree") is True and rd.get("n_diverging") == 0
               and bool(corner) and all(x.get("iss_stop") != "max_steps" for x in corner)
               and (rd.get("sources") or {}).get("rtl_sha256", {}).get("epv32_core.v") == core)
    check("随机差分关闭且 corner 未被截断", rand_ok,
          {"programs": rd.get("programs"), "agree": rd.get("n_agree"),
           "corner_stop": [x.get("iss_stop") for x in corner],
           "archive_core": (rd.get("sources") or {}).get("rtl_sha256", {}).get("epv32_core.v"),
           "current_core": core})
    formal_p, formal = find_json("results/opt/verify/**/*.json",
                                 lambda d: d.get("all_proved") is True)
    if formal_p is None:
        formal_p, formal = find_json("results/formal/**/*.json",
                                     lambda d: d.get("all_proved") is True)
    check("关键 EPV 算术性质有形式证明归档", formal_p is not None,
          rel(formal_p) if formal_p else "缺 all_proved=true 的形式证明 JSON")

    board_report = pynq_report(ROOT)
    check("PYNQ-Z2 三种推理模式通过实板验证", board_report is not None,
          rel(board_report) if board_report else "缺少 PYNQ-Z2 实板输出")
    top = ROOT / "rtl/board/epv32_pynq_top.v"
    check("PYNQ-Z2 顶层与同步存储模块存在", top.is_file(), rel(top))
    pp = ROOT / "results/sim/epv_profile.json"
    prof = load(pp) if pp.is_file() else {}
    pu = prof.get("uart", "")
    prof_keys = ("PROFILE_MEM_WORDS", "PROFILE_DOT_OPS", "PROFILE_MAC_OPS",
                 "PROFILE_ACTIVE_LANES", "PROFILE_TOTAL_LANES",
                 "PROFILE_STALL_CYCLES", "PROFILE_TRAPS")
    prof_metrics = {k: int(v) for k, v in re.findall(
        r"(PROFILE_[A-Z_]+)\s+(\d+)", pu)}
    profile_ok = (prof.get("verdict") == "PASS" and "PROFILE_OK" in pu
                  and all(k in prof_metrics for k in prof_keys)
                  and prof_metrics.get("PROFILE_MEM_WORDS", 0) > 0
                  and prof_metrics.get("PROFILE_DOT_OPS", 0) > 0
                  and prof_metrics.get("PROFILE_MAC_OPS", 0) > 0
                  and prof_metrics.get("PROFILE_TOTAL_LANES", 0) >
                      prof_metrics.get("PROFILE_ACTIVE_LANES", -1) >= 0
                  and prof_metrics.get("PROFILE_STALL_CYCLES", 0) > 0
                  and prof_metrics.get("PROFILE_TRAPS", 0) > 0
                  and prof.get("rtl_sha256", {}).get("epv32_core.v") == core
                  and '("epv_profile", s_epv_profile)' in text("flow/run_all.py"))
    check("EPV profile 七类计数器实测并接入认证矩阵", profile_ok,
          {"archive": rel(pp) if pp.is_file() else None,
           "metrics": prof_metrics, "matrix_gate_registered":
           '("epv_profile", s_epv_profile)' in text("flow/run_all.py")})

    # Kernel 与 AutoTile。
    kernel_report = (ROOT / "results/opt/kernel_report.md").is_file()
    kernel_p, kernel = find_json("results/opt/kernel/runs/*.json",
                                 lambda d: d.get("verdict") == "PASS"
                                 and d.get("metrics", {}).get("bit_exact") is True)
    ksum = load(ROOT / "results/opt/kernel/summary.json") if (ROOT / "results/opt/kernel/summary.json").is_file() else {}
    check("Kernel 实验与最佳模板归档",
          kernel_report and kernel_p is not None and ksum.get("n_pass") == 11,
          {"report": kernel_report, "archive": rel(kernel_p) if kernel_p else None,
           "arms_pass": ksum.get("n_pass"), "best": ksum.get("best_arm"),
           "best_cycles": ksum.get("best_epv_cycles")})
    at_files = list((ROOT / "tools/autotile").glob("*.py")) if (ROOT / "tools/autotile").is_dir() else []
    at_report = (ROOT / "results/opt/autotile_report.md").is_file()
    at_p, at = find_json("results/opt/autotile/run.json",
                         lambda d: d.get("gate") == "PASS"
                         and d.get("correctness", {}).get("cifar", {}).get("status") == "PASS"
                         and d.get("correctness", {}).get("kws", {}).get("status") == "PASS")
    check("AutoTile 源码、报告与 CIFAR/KWS 逐位归档", len(at_files) >= 3 and at_report and at_p is not None,
          {"python_files": len(at_files), "report": at_report,
           "archive": rel(at_p) if at_p else None,
           "cifar_mismatches": at.get("correctness", {}).get("cifar", {}).get("mismatches") if at else None,
           "kws_mismatches": at.get("correctness", {}).get("kws", {}).get("mismatches") if at else None})
    check("AutoTile 提供 KWS 1D 接口",
          "1D" in text("results/opt/autotile_report.md")
          or any("1d" in p.name.lower() or "conv1d" in p.name.lower() for p in at_files),
          "results/opt/autotile_report.md 或 1D 模块")

    # KWS。
    kws_report = (ROOT / "results/opt/kws_report.md").is_file()
    kws_p, kws = find_json("results/opt/kws/**/*.json",
                           lambda d: d.get("verdict") == "PASS")
    if kws_p is None:
        kws_p, kws = find_json("results/bench/kws/**/*.json",
                               lambda d: d.get("verdict") == "PASS")
    kws_export = bool(list((ROOT / "sw").rglob("*kws*.json"))) or bool(list((ROOT / "sw").rglob("*kws*.h")))
    check("离线 KWS 源码/导出/基准闭环", kws_report and kws_p is not None and kws_export,
          {"report": kws_report, "archive": rel(kws_p) if kws_p else None,
           "top1": kws.get("top1") if kws else None, "export": kws_export})

    # 文档、Demo、许可证和提交面。
    wl = load(ROOT / "results/word_limits.json") if (ROOT / "results/word_limits.json").is_file() else {}
    check("官方五节字数全部合规", wl.get("all_within") is True,
          {"violations": wl.get("violations"), "sections": len(wl.get("sections", []))})
    dv = load(ROOT / "results/demo/demo_video.json") if (ROOT / "results/demo/demo_video.json").is_file() else {}
    demo_mp4 = ROOT / "results/demo/demo_video.mp4"
    demo_ok = (dv.get("duration_s", 1e9) <= 600
               and dv.get("size_bytes", 1 << 60) <= 100 * 1048576
               and demo_mp4.is_file()
               and dv.get("size_bytes") == demo_mp4.stat().st_size
               and dv.get("sha256") == sha256(demo_mp4)
               and dv.get("generation", {}).get("rtl_sha256_head") == core[:16])
    check("Demo 不超过 10 分钟/100 MB 且属于当前 RTL 代", demo_ok,
          {"duration_s": dv.get("duration_s"), "size_bytes": dv.get("size_bytes"),
           "sha256_match": dv.get("sha256") == sha256(demo_mp4) if demo_mp4.is_file() else False,
           "generation_head": dv.get("generation", {}).get("rtl_sha256_head"),
           "current_head": core[:16]})
    docx = ROOT / "docs/参赛项目设计报告.docx"
    pptx = ROOT / "docs/答辩PPT.pptx"
    docs_fresh = (docx.is_file() and pptx.is_file()
                  and docx.stat().st_mtime >= (ROOT / "docs/参赛项目设计报告.md").stat().st_mtime
                  and pptx.stat().st_mtime >= (ROOT / "flow/build_ppt.py").stat().st_mtime)
    check("DOCX/PPTX 当前代渲染件存在且不旧于真源", docs_fresh,
          {"docx": str(docx.relative_to(ROOT)), "pptx": str(pptx.relative_to(ROOT)),
           "docx_mtime": docx.stat().st_mtime if docx.is_file() else None,
           "pptx_mtime": pptx.stat().st_mtime if pptx.is_file() else None,
           "report_src_mtime": (ROOT / "docs/参赛项目设计报告.md").stat().st_mtime,
           "ppt_src_mtime": (ROOT / "flow/build_ppt.py").stat().st_mtime})
    lic = load(ROOT / "refs/THIRD_PARTY_LICENSES/manifest.json") if (ROOT / "refs/THIRD_PARTY_LICENSES/manifest.json").is_file() else {}
    counts = lic.get("status_counts", {})
    check("第三方许可证无 MISSING/CORRUPT",
          counts.get("COPIED", 0) + counts.get("VERIFIED", 0) >= 16
          and counts.get("MISSING", 0) == 0 and counts.get("CORRUPT", 0) == 0,
          counts)
    ph = load(ROOT / "results/opt/package_hygiene_audit.json") if (ROOT / "results/opt/package_hygiene_audit.json").is_file() else {}
    check("提交包 dry-run 与排除门通过",
          ph.get("submission_dry_run", {}).get("problems") == 0
          and ph.get("submission_selftest", {}).get("verdict") == "OK",
          {"dry_run": ph.get("submission_dry_run"), "selftest": ph.get("submission_selftest")})

    # 明确保留人工/未测边界，不把“没做”改成“通过”。
    declared_manual = isinstance(dv.get("not"), list) and u"没有实物上板画面" in dv["not"]
    check("物理上板、能耗、真人录音未授权项已声明", declared_manual,
          {"not": dv.get("not"), "energy": "未测必须保持 null"}, required=False)

    failed = sum(x["status"] == "FAIL" for x in R)
    manual = sum(x["status"] == "MANUAL" for x in R)
    return {"schema": "epv32.optimization.goal_audit.v1",
            "all_pass": failed == 0,
            "failed": failed, "manual": manual, "checks": len(R),
            "source_sha256": hashes, "results": R}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = audit()
    if args.write:
        p = ROOT / "results/opt/goal_audit.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
