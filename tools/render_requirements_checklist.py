#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render the prompt-to-artifact checklist from the read-only full audit."""
from __future__ import print_function
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    audit_path = ROOT / "results/opt/full_prompt_audit.json"
    if not audit_path.is_file():
        raise SystemExit("missing results/opt/full_prompt_audit.json; run tools/verify_full_prompt.py --write")
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    lines = [
        "# EPV32 全方向提示词—产物验收清单",
        "",
        "> 本文件由 `tools/verify_full_prompt.py --write` 的真实只读审计结果生成。",
        "> PASS 只表示当前工作树存在可核证据；FAIL 表示自动项尚未闭环；MANUAL 必须由用户本人完成，禁止伪造。",
        "",
        "## 总结",
        "",
        "- 检查项：%d" % data["checks"],
        "- PASS：%d" % sum(r["status"] == "PASS" for r in data["rows"]),
        "- FAIL：%d" % data["failed"],
        "- MANUAL：%d" % data["manual"],
        "- 自动项总判决：`%s`" % ("PASS" if data["all_pass"] else "BLOCKED"),
        "",
        "## 逐项映射",
        "",
        "| Wave | 要求 | 状态 | 证据 |",
        "|---|---|---|---|",
    ]
    for row in data["rows"]:
        ev = row.get("evidence")
        if isinstance(ev, list):
            ev = "<br>".join("`%s`" % x for x in ev)
        elif isinstance(ev, dict):
            ev = "<br>".join("`%s=%s`" % (k, v) for k, v in ev.items())
        elif ev:
            ev = "`%s`" % ev
        else:
            ev = row.get("note", "")
        ev = str(ev).replace("|", "\\|").replace("\n", " ")
        lines.append("| %s | %s | **%s** | %s |" %
                     (row["wave"], row["requirement"], row["status"], ev))
    lines += [
        "",
        "## 人工边界",
        "",
        "真实 PR/MR、物理烧写、USB 功耗计、真人出镜、远程 HPC 训练授权和现场答辩不属于可自动伪造的完成项。",
        "在用户完成并提供真实链接/读数/录像前，它们始终保持 MANUAL。",
        "",
    ]
    dest = ROOT / "results/opt/requirements_checklist.md"
    dest.write_text("\n".join(lines), encoding="utf-8")
    print("REQUIREMENTS_CHECKLIST_OK rows=%d failed=%d manual=%d" %
          (data["checks"], data["failed"], data["manual"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
