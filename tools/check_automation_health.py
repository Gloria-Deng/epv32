#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run and archive selftests for the optimization-era automation tools."""
from __future__ import print_function
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = (
    ("manual_claims", [sys.executable, "tools/check_manual_claims.py", "--selftest"], "MANUAL_CLAIMS_SELFTEST_OK"),
    ("video_limits", [sys.executable, "tools/check_video_limits.py", "--selftest"], "VIDEO_LIMITS_SELFTEST_OK"),
)


def main():
    rows = []
    for name, cmd, verdict in COMMANDS:
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, timeout=120)
        out = (p.stdout + b"\n" + p.stderr).decode("utf-8", errors="replace")
        ok = p.returncode == 0 and verdict in out
        rows.append({"name": name, "command": cmd, "rc": p.returncode,
                     "verdict_line": verdict, "ok": ok, "output": out.strip()})
    result = {"schema": "epv32.automation_health.v1",
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "verdict": "PASS" if all(r["ok"] for r in rows) else "FAIL",
              "n_pass": sum(r["ok"] for r in rows), "n_total": len(rows), "checks": rows}
    dest = ROOT / "results/opt/automation_health.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
