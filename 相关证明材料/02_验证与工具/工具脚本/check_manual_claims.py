#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reject unsupported claims about manual board/power/PR/video actions."""
from __future__ import print_function
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TEXT_FILES = (
    "README.md", "docs/参赛项目设计报告.md", "docs/附件A_缺陷与门禁台账.md",
    "docs/答辩PPT.md", "demo/README.md", "demo/演示脚本与讲稿.md",
    "demo/人工验收与拍摄清单.md",
)
NEGATION = re.compile(r"未|没有|尚未|不代表|不声称|不出现|不可以|只能|才能|仅当|如果|若|待|禁止|不得|不能|无法|缺少|模板|检查|必须|方可|无证据|拦截")
CLAIMS = (
    ("physical_board", re.compile(r"已(?:经)?(?:物理)?上板|上板验证(?:已)?通过|已成功烧写")),
    ("power", re.compile(r"实测功耗(?:为|是|[:：])|功耗已测|mJ/次(?:推理)?[:：]?\s*\d")),
    ("pr", re.compile(r"已(?:经)?(?:提交|创建).{0,8}(?:PR|MR)|PR/MR已(?:提交|合并)|已合并")),
    ("human_video", re.compile(r"真人出镜(?:已完成|已拍摄)|真人视频已(?:完成|拍摄)")),
    ("microphone", re.compile(r"实时麦克风(?:已|验证)|麦克风实时采集已验证")),
)
FIXTURES = ("unsupported-board", "negated-board", "unsupported-power", "supported-power",
            "unsupported-pr", "supported-pr", "unsupported-video", "supported-video")


def load(root, rel):
    p = root / rel
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def pynq_report(root):
    reports = (root / "03_实验与结果/results/bench/board").glob("pynq_z2_*.txt")
    for report in sorted(reports, reverse=True):
        lines = report.read_text(encoding="utf-8").splitlines()
        if "EPV32_PYNQ_OK" in lines and "EPV32 PYNQ-Z2: CIFAR-10 INT8" in lines:
            return report
    return None


def evidence(root, kind, texts):
    if kind == "physical_board":
        return pynq_report(root) is not None
    if kind == "power":
        return load(root, "03_实验与结果/results/bench/board/pynq_z2_power.json").get("measured") is True
    if kind == "pr":
        return bool(re.search(r"https://(?:github\.com|gitee\.com)/[^\s)]+/(?:pull|merge_requests)/\d+",
                              "\n".join(texts)))
    if kind == "human_video":
        d = load(root, "03_实验与结果/results/opt/manual_action_status.json")
        item = next((x for x in d.get("items", []) if x.get("id") == "human_video"), {})
        return item.get("status") == "COMPLETE" and bool(item.get("evidence_paths"))
    if kind == "microphone":
        return load(root, "03_实验与结果/results/bench/board/manual_peripherals.json").get("microphone_connected") is True
    return False


def audit(root=ROOT):
    problems = []
    checked = 0
    texts = []
    for rel in TEXT_FILES:
        p = root / rel
        if p.is_file():
            t = p.read_text(encoding="utf-8", errors="replace")
            texts.append(t)
            for lineno, line in enumerate(t.splitlines(), 1):
                for kind, pat in CLAIMS:
                    if not pat.search(line):
                        continue
                    checked += 1
                    if NEGATION.search(line):
                        continue
                    if not evidence(root, kind, texts):
                        problems.append({"file": rel, "line": lineno, "kind": kind,
                                         "text": line.strip(), "reason": "missing real evidence"})
    return {"schema": "epv32.manual_claims_audit.v1", "verdict": "PASS" if not problems else "FAIL",
            "claims_checked": checked, "problems": problems,
            "rule": "negated or pending claims are allowed; positive completion claims require real evidence"}


def selftest():
    names = []
    with tempfile.TemporaryDirectory(prefix="epv32_claims_") as td:
        root = Path(td)
        (root / "docs").mkdir()
        (root / "demo").mkdir()
        report = root / "docs/参赛项目设计报告.md"
        def case(name, body):
            names.append(name)
            report.write_text(body, encoding="utf-8")
            return audit(root)
        d = case("unsupported-board", "本项目已上板验证。")
        assert d["verdict"] == "FAIL" and d["problems"][0]["kind"] == "physical_board"
        d = case("negated-board", "本项目尚未上板验证。")
        assert d["verdict"] == "PASS"
        d = case("unsupported-power", "实测功耗为 12.5 mJ/次。")
        assert d["verdict"] == "FAIL" and d["problems"][0]["kind"] == "power"
        p = root / "03_实验与结果/results/bench/board/pynq_z2_power.json"
        p.parent.mkdir(parents=True)
        p.write_text('{"measured": true}', encoding="utf-8")
        d = case("supported-power", "实测功耗为 12.5 mJ/次。")
        assert d["verdict"] == "PASS"
        d = case("unsupported-pr", "已提交 PR。")
        assert d["verdict"] == "FAIL" and d["problems"][0]["kind"] == "pr"
        d = case("supported-pr", "已提交 PR：https://github.com/example/project/pull/1。")
        assert d["verdict"] == "PASS"
        d = case("unsupported-video", "真人出镜已完成。")
        assert d["verdict"] == "FAIL" and d["problems"][0]["kind"] == "human_video"
        s = root / "03_实验与结果/results/opt/manual_action_status.json"
        s.parent.mkdir(parents=True, exist_ok=True)
        s.write_text(json.dumps({"items": [{"id": "human_video", "status": "COMPLETE",
                                            "evidence_paths": ["video.mp4"]}]}), encoding="utf-8")
        d = case("supported-video", "真人出镜已完成。")
        assert d["verdict"] == "PASS"
    print("MANUAL_CLAIMS_SELFTEST_OK %d/%d" % (len(names), len(FIXTURES)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    out = audit()
    if args.write:
        p = ROOT / "03_实验与结果/结构化记录/opt__manual_claims_audit.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
