#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Yosys 内置 SAT 证明真实 EPV 组合算术性质，不依赖外部 SMT 求解器。"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "flow"))
from atomic_json import write_json_atomic

YOSYS = os.environ.get("YOSYS", r"E:\msys64\ucrt64\bin\yosys.exe")
LOG = os.path.join("results", "opt", "verify", "formal_sat.log")
OUT = os.path.join("results", "opt", "verify", "formal_summary.json")
PROPS = ["VADD8", "VSUB8", "VPOOL2", "VREQ4", "VMAC4", "VDOT8"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    cmd = [YOSYS, "-Q", "-T", "-p",
           "read_verilog -formal -DFORMAL -I rtl rtl/epv32_defs.vh "
           "rtl/epv32_epv.v rtl/formal/epv_arith_formal.v; "
           "prep -top epv_arith_formal; flatten epv_arith_formal; async2sync; "
           "select -module epv_arith_formal; "
           "sat -seq 2 -set-init-zero -prove proof_ok 1'b1 -verify "
           "-show-inputs -show-outputs"]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = p.stdout.decode("utf-8", "replace")
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write(log)
    ok = p.returncode == 0 and "SAT proof finished - no model found: SUCCESS!" in log
    version = subprocess.run([YOSYS, "-V"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT).stdout.decode("utf-8", "replace").strip()
    out = {
        "schema": "epv32.formal.summary.v1",
        "all_proved": ok,
        "properties": PROPS,
        "scope": "真实 epv32_epv.v 的组合运算数据通路；VRF 读值视为任意输入，"
                 "覆盖全部 128-bit 向量组合。",
        "not_covered": ["PMP/地址映射/总线异常", "LVB/SVB 多拍搬运时序",
                        "整核退休与中断交互"],
        "tool": version,
        "command": cmd,
        "returncode": p.returncode,
        "wall_s": round(time.time() - t0, 2),
        "source_sha256": {
            "rtl/epv32_epv.v": sha("rtl/epv32_epv.v"),
            "rtl/epv32_defs.vh": sha("rtl/epv32_defs.vh"),
            "rtl/formal/epv_arith_formal.v": sha("rtl/formal/epv_arith_formal.v"),
        },
        "log": LOG.replace("\\", "/"),
    }
    write_json_atomic(OUT, out)
    print("EPV_FORMAL_%s properties=%d wall_s=%.2f" %
          ("PROVED" if ok else "FAIL", len(PROPS), out["wall_s"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
