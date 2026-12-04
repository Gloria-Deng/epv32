#!/usr/bin/env python3
"""Compile and run only the 16-clip KWS smoke benchmark on EPV32 simulation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flow"))
from atomic_json import write_json_atomic
from rt import build_elf, run_sim, symbols, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-cyc", type=int, default=50_000_000)
    a = ap.parse_args()
    srcs = [str(ROOT / "sw" / "kws" / n) for n in
            ["kws_int8.c", "kws_runtime.c", "kws_bench.c"]]
    elf, binf, _ = build_elf("kws_bench", srcs)
    syms = symbols(elf)
    r = run_sim("kws_bench", binf, syms, max_cyc=a.max_cyc,
                trace=False, aname="kws_bench_kws")
    v, code = verdict(r)
    r["verdict"] = v
    r["src_sha256"] = {Path(p).name: __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()
                       for p in srcs}
    out = os.path.join(ROOT, "results", "sim", "kws_bench_kws.json")
    write_json_atomic(out, r)
    print("KWS_SIM_VERDICT=%s code=%s cycles=%s retired=%s" %
          (v, code, r.get("cycles"), r.get("retired")))
    print("KWS_SIM_RESULT=" + out.replace("\\", "/"))
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
