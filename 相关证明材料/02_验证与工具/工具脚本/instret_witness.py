#!/usr/bin/env python3
"""独立核对 minstret 有没有把多周期指令的冻结拍算成退休指令。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
BASE = 0x80000000


def classify(w):
    op = w & 0x7F
    f3 = (w >> 12) & 7
    f7 = (w >> 25) & 0x7F
    if op == 0x2B and f3 == 0:
        return {1: "VDOT8", 2: "VMAC4", 3: "VADD8", 4: "VREQ4", 5: "VMAX8",
                6: "VRELU8", 7: "VSRA4", 8: "VZERO", 9: "VPOOL2",
                10: "VSUB8", 11: "VMIN8"}.get(f7, "CUSTOM1?")
    if op == 0x0B:
        return {0: "LVB", 1: "SVB", 2: "MVX", 3: "XMV",
                4: "CFG", 5: "CFGR"}.get(f3, "CUSTOM0?")
    return None


def probe(arc, trace, image, expect=None):
    r = json.load(io.open(arc, encoding="utf-8"))
    img = io.open(image, "rb").read()
    nw = len(img) // 4
    counts = {}
    nrec = outside = 0
    with io.open(trace, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln.startswith("R "):
                continue
            nrec += 1
            p = ln.split()
            if len(p) < 2:
                outside += 1
                continue
            idx = (int(p[1], 16) - BASE) >> 2
            if idx < 0 or idx >= nw:
                outside += 1
                continue
            k = classify(int.from_bytes(img[idx * 4:idx * 4 + 4], "little"))
            if k:
                counts[k] = counts.get(k, 0) + 1
    print("%-12s trace_R=%d  archive_total_retired=%d  outside=%d" %
          (os.path.basename(arc), nrec, r.get("total_retired", -1), outside))
    for k in sorted(counts):
        line = "             %-8s retired_in_trace=%d" % (k, counts[k])
        if expect and k in expect:
            line += "  expected_from_source=%d  %s" % (
                expect[k], "MATCH" if expect[k] == counts[k] else "MISMATCH")
        print(line)
    epv_inst = r.get("epv_instret")
    epv_cyc = r.get("epv_cycles")
    if epv_inst and epv_cyc:
        print("             CSR 口径 EPV_INST=%s EPV_CYC=%s CPI=%.3f"
              % (epv_inst, epv_cyc, epv_cyc / float(epv_inst)))
    return counts, nrec, r


if __name__ == "__main__":


    probe(os.path.join("03_实验与结果/results", "sim", "nn_bench.json"),
          os.path.join("03_实验与结果/results", "trace", "nn_bench.txt"),
          os.path.join("build", "elf", "nn_bench.bin"),
          expect={"VDOT8": 16 * 9 * 4, "VREQ4": 16 * 1})
    print()
    probe(os.path.join("03_实验与结果/results", "sim", "nn_net.json"),
          os.path.join("03_实验与结果/results", "trace", "nn_net.txt"),
          os.path.join("build", "elf", "nn_net.bin"))
    print()
    if os.path.isfile(os.path.join("03_实验与结果/results", "sim", "nn_cifar.json")):
        probe(os.path.join("03_实验与结果/results", "sim", "nn_cifar.json"),
              os.path.join("03_实验与结果/results", "trace", "nn_cifar.txt"),
              os.path.join("build", "elf", "nn_cifar.bin"))
