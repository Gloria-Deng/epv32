#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render the kernel ablation archive from the authoritative run summary."""
from __future__ import print_function
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "flow"))
from atomic_json import write_json_atomic


def sha(path):
    p = ROOT / path
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    summary = json.loads((ROOT / "results/opt/kernel/summary.json").read_text(encoding="utf-8"))
    current = {name: sha("rtl/" + name) for name in
               ("epv32_core.v", "epv32_epv.v", "epv32_csr.v", "epv32_defs.vh")}
    arms = []
    for arm in summary.get("arms", []):
        old = arm.get("rtl_sha256", {})
        arms.append({
            "name": arm.get("arm", {}).get("name"),
            "role": arm.get("arm", {}).get("role"),
            "changed": arm.get("arm", {}).get("changed"),
            "verdict": arm.get("verdict"),
            "samples": arm.get("samples"),
            "metrics": arm.get("metrics"),
            "instruction_census": arm.get("instruction_census"),
            "scalar_glue": arm.get("scalar_glue"),
            "archive": arm.get("archive"),
            "archive_sha256": arm.get("archive_sha256"),
            "source_sha256": arm.get("source_sha256"),
            "template_sha256": arm.get("template_sha256"),
            "rtl_sha256": old,
            "current_rtl_match": all(old.get(k) == v for k, v in current.items()),
        })
    out = {
        "schema": "epv32.kernel.ablation.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_summary": "results/opt/kernel/summary.json",
        "source_summary_sha256": sha("results/opt/kernel/summary.json"),
        "current_rtl_sha256": current,
        "all_arms_current": all(a["current_rtl_match"] for a in arms),
        "n_arms": len(arms),
        "n_pass": sum(a["verdict"] == "PASS" for a in arms),
        "control_cycles": summary.get("control_cycles"),
        "best_arm": summary.get("best_arm"),
        "best_cycles": summary.get("best_cycles"),
        "speedup_vs_control": summary.get("speedup_vs_control"),
        "arms": arms,
        "negative_results": summary.get("negative_results", []),
        "note": "Historical runs are retained explicitly; all_arms_current=false requires a rerun before current-generation claims.",
    }
    dest = ROOT / "results/opt/kernel/ablation.json"
    write_json_atomic(str(dest), out)
    print("KERNEL_ABLATION_OK arms=%d pass=%d current=%s" %
          (out["n_arms"], out["n_pass"], out["all_arms_current"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
