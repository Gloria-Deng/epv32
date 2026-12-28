#!/usr/bin/env python3
"""Enumerate CIFAR convolution-kernel arms with the real Verilator simulator."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/工具脚本"))
from atomic_json import write_json_atomic
import rt
from cifar_archive import shape_from_header, expected_macs

OUTDIR = os.path.join("03_实验与结果/results", "opt", "kernel")
RUNDIR = os.path.join(OUTDIR, "runs")
SUMMARY = os.path.join(OUTDIR, "summary.json")

ARMS = [
    {"id": 0, "name": "control16", "source": "01_设计源码/基准程序/nn_cifar.c",
     "defs": {}, "symbol": "conv_epv", "changed": "16 scalar accumulators; NHWC y->x->k->16oc",
     "role": "control"},
    {"id": 1, "name": "dot4_nhwc", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "1"}, "symbol": "conv_selected",
     "changed": "COUT tile 16->4; four named scalar accumulators", "role": "tile"},
    {"id": 2, "name": "dot8_nhwc", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "2"}, "symbol": "conv_selected",
     "changed": "COUT tile 4->8; eight named scalar accumulators", "role": "tile"},
    {"id": 3, "name": "dot4_oc_major", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "3"}, "symbol": "conv_selected",
     "changed": "loop order pixel-major->output-channel-major; tile stays 4", "role": "layout"},
    {"id": 4, "name": "dot4_ws_x4", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "4"}, "symbol": "conv_selected",
     "changed": "reuse four weight vectors across four horizontal pixels", "role": "layout"},
    {"id": 5, "name": "vmac_bcast4", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "5"}, "symbol": "conv_selected",
     "changed": "scalar DOT accumulators->MVX+VMAC4, COUT tile 4", "role": "packed"},
    {"id": 6, "name": "vmac_bcast8", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "6"}, "symbol": "conv_selected",
     "changed": "packed COUT tile 4->8", "role": "tile"},
    {"id": 7, "name": "vmac_bcast16", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "7"}, "symbol": "conv_selected",
     "changed": "packed COUT tile 8->16; four vector accumulators", "role": "packed"},
    {"id": 8, "name": "vmac_bcast16_pad16", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "8"}, "symbol": "conv_selected",
     "changed": "force CIF layer-1 CIN_REAL 3->16 (padding arm)", "role": "padding"},
    {"id": 9, "name": "vmac_bcast16_tail", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "9"}, "symbol": "conv_selected",
     "changed": "same bcast16 network plus 24 COUT=6 tail/padding probes", "role": "tail"},
    {"id": 10, "name": "vmac_joint_space_channel", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "10"}, "symbol": "conv_joint4",
     "changed": "joint 4-kernel-space x input-channel packing; activation pack timed", "role": "layout"},
    {"id": 11, "name": "control16_fullcheck", "source": "01_设计源码/基准程序/nn_cifar_opt.c",
     "defs": {"KERNEL_ARM": "0"}, "symbol": "conv_epv",
     "changed": "same control kernel with full Python per-layer byte reference", "role": "validation"},
]

COMMON_KEYS = ("NSAMP", "MACS_EXEC", "MACS_INFO", "REF_CYC", "EPV_CYC",
               "REF_INST", "EPV_INST", "SPEEDUP_X1000",
               "CYC_PER_MAC_EXEC_EPV_X100", "TOP1_REF", "TOP1_EPV",
               "ARGMAX_REF_VS_PY", "ARGMAX_REF_VS_EPV", "LAYER_MISMATCH",
               "PY_LAYER_MISMATCH", "PY_LOGIT_MISMATCH")
OPT_KEYS = ("ARM_ID", "EPV_CYC_L1", "EPV_CYC_L2", "EPV_CYC_TAIL",
            "PACK_CYC", "PACK_INST", "L1_MISMATCH", "L2_MISMATCH",
            "POOL_MISMATCH", "LOGIT_MISMATCH", "TAIL_PROBE_MISMATCH",
            "PY_L1_BYTE_MISMATCH", "PY_L2_BYTE_MISMATCH",
            "PY_POOL_BYTE_MISMATCH", "PY_LOGIT_BYTE_MISMATCH",
            "PY_OPT_L1_BYTE_MISMATCH", "PY_OPT_L2_BYTE_MISMATCH",
            "PY_OPT_POOL_BYTE_MISMATCH", "PY_OPT_LOGIT_BYTE_MISMATCH")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def parse_uart(txt, arm):
    txt = txt.replace("\r\n", "\n")
    keys = COMMON_KEYS + (() if arm["id"] == 0 else OPT_KEYS)
    kv = {}
    for k in keys:
        m = re.search(r"(?m)^%s (\d+)$" % k, txt)
        if not m:
            raise ValueError("missing UART field %s" % k)
        kv[k] = int(m.group(1))
    if arm["id"] == 0:
        if "CIF_NET_DONE" not in txt:
            raise ValueError("missing completion marker CIF_NET_DONE")
    else:
        if "KERNEL_OPT_DONE" not in txt:
            raise ValueError("missing completion marker KERNEL_OPT_DONE")
        m = re.search(r"(?m)^ARM_NAME (\S+)$", txt)
        if not m or m.group(1) != arm["name"]:
            raise ValueError("ARM_NAME does not match selected arm")
    return kv


def function_window(syms, name):
    lo = syms.get(name)
    if lo is None:
        raise ValueError("ELF has no symbol " + name)
    higher = [v for v in syms.values() if lo < v < lo + 0x20000]
    if not higher:
        raise ValueError("no upper bound for symbol " + name)
    return lo, min(higher)


def validate(arm, r, kv, counts, sh, me, mi):
    p = []
    v, code = rt.verdict(r)
    if v != "PASS" or code != 0:
        p.append("simulator verdict=%s commit=%r" % (v, code))
    if kv.get("NSAMP") != 24:
        p.append("NSAMP=%r, expected 24" % kv.get("NSAMP"))
    if kv.get("MACS_EXEC") != me or kv.get("MACS_INFO") != mi:
        p.append("MAC denominator differs from header-derived value")
    for k in ("LAYER_MISMATCH", "PY_LAYER_MISMATCH", "PY_LOGIT_MISMATCH"):
        if kv.get(k) != 0:
            p.append("%s=%r" % (k, kv.get(k)))
    if arm["id"] != 0:
        for k in ("L1_MISMATCH", "L2_MISMATCH", "POOL_MISMATCH",
                  "LOGIT_MISMATCH", "TAIL_PROBE_MISMATCH",
                  "PY_L1_BYTE_MISMATCH", "PY_L2_BYTE_MISMATCH",
                  "PY_POOL_BYTE_MISMATCH", "PY_LOGIT_BYTE_MISMATCH",
                  "PY_OPT_L1_BYTE_MISMATCH", "PY_OPT_L2_BYTE_MISMATCH",
                  "PY_OPT_POOL_BYTE_MISMATCH", "PY_OPT_LOGIT_BYTE_MISMATCH"):
            if kv.get(k) != 0:
                p.append("%s=%r" % (k, kv.get(k)))
        if kv["EPV_CYC"] != kv["EPV_CYC_L1"] + kv["EPV_CYC_L2"] + kv["EPV_CYC_TAIL"]:
            p.append("EPV layer cycles do not sum to total")
    if kv.get("ARGMAX_REF_VS_PY") != 24 or kv.get("ARGMAX_REF_VS_EPV") != 24:
        p.append("argmax agreement is not 24/24")
    if kv["EPV_INST"] > r.get("retired", 0):
        p.append("EPV_INST exceeds total retired instructions")
    if kv["REF_CYC"] + kv["EPV_CYC"] > r.get("cycles", 0):
        p.append("timed cycle sum exceeds simulator total")
    exact = kv["REF_CYC"] * 1000 // kv["EPV_CYC"] if kv["EPV_CYC"] else 0
    if abs(exact - kv["SPEEDUP_X1000"]) > 1:
        p.append("printed speedup is inconsistent with cycles")
    if not counts or counts.get("instructions", 0) <= 0:
        p.append("no valid retired-instruction census")
    else:
        if counts["instructions"] != counts["epv_total"] + counts["scalar_total"]:
            p.append("instruction census does not partition EPV/scalar")
        if counts.get("window_lo") != r.get("count_window_lo"):
            p.append("census window lower bound mismatch")
        if counts.get("window_hi") != r.get("count_window_hi"):
            p.append("census window upper bound mismatch")
        if arm["role"] in ("packed", "padding", "tail", "layout") and arm["id"] >= 5 \
                and counts.get("vmac4", 0) <= 0:
            p.append("packed arm census contains no VMAC4; wrong PC window")
        if arm["id"] in (0, 1, 2, 3, 4) and counts.get("dot8", 0) <= 0:
            p.append("DOT arm census contains no DOT8; wrong PC window")
    return p


def run_arm(arm, max_cyc):
    started = time.time()
    name = "kernel_" + arm["name"]
    try:
        elf, binf, _ = rt.build_elf(name, [arm["source"]], extra_defs=arm["defs"])
        syms = rt.symbols(elf)
        lo, hi = function_window(syms, arm["symbol"])
        os.environ.update({"EPV_COUNT_PC": "1", "EPV_COUNT_LO": hex(lo),
                           "EPV_COUNT_HI": hex(hi)})
        r = rt.run_sim(name, binf, syms, max_cyc=max_cyc, trace=False, aname=name)
        v, code = rt.verdict(r)
        r["verdict"] = v
        r["count_window_lo"] = hex(lo)
        r["count_window_hi"] = hex(hi)
        rt.write_json_atomic(os.path.join("03_实验与结果/results", "sim", name + ".json"), r)
        kv = parse_uart(r["uart"], arm)
        sh = shape_from_header()
        me, mi = expected_macs(sh)
        problems = validate(arm, r, kv, r.get("pc_counts"), sh, me, mi)
        counts = r.get("pc_counts") or {}
        metrics = {
            "ref_cycles": kv["REF_CYC"], "epv_cycles": kv["EPV_CYC"],
            "ref_instret": kv["REF_INST"], "epv_instret": kv["EPV_INST"],
            "ref_cpi": round(kv["REF_CYC"] / kv["REF_INST"], 6),
            "epv_cpi": round(kv["EPV_CYC"] / kv["EPV_INST"], 6),
            "speedup": round(kv["SPEEDUP_X1000"] / 1000.0, 6),
            "cyc_per_mac_exec": kv["CYC_PER_MAC_EXEC_EPV_X100"] / 100.0,
            "lane_efficiency_pct": round(100.0 * kv["MACS_INFO"] / kv["MACS_EXEC"], 6),
            "macs_exec": kv["MACS_EXEC"], "macs_info": kv["MACS_INFO"],
            "top1_ref": kv["TOP1_REF"], "top1_epv": kv["TOP1_EPV"],
            "bit_exact": not problems,
            "per_layer_cycles": ({k[4:].lower(): kv[k] for k in
                                  ("EPV_CYC_L1", "EPV_CYC_L2", "EPV_CYC_TAIL")}
                                 if arm["id"] != 0 else None),
            "weight_pack_cycles": kv.get("PACK_CYC", 0),
            "weight_pack_instret": kv.get("PACK_INST", 0),
        }
        out = {
            "schema_version": 1, "arm": arm, "samples": kv["NSAMP"],
            "gate": "PASS" if not problems else "FAIL", "gate_problems": problems,
            "verdict": v, "commit_val": code, "metrics": metrics,
            "instruction_census": counts,
            "scalar_glue": counts.get("scalar_total", 0),
            "scalar_memory": counts.get("scalar_loads", 0) + counts.get("scalar_stores", 0),
            "uart": r["uart"], "run_archive": "03_实验与结果/results/sim/%s.json" % name,
            "source_sha256": sha(arm["source"]),
            "template_sha256": sha("01_设计源码/基准程序/epv_conv_kernel.h") if arm["id"] != 0 else None,
            "control_source_sha256": sha("01_设计源码/基准程序/nn_cifar.c"),
            "python_ref_header_sha256": sha("01_设计源码/基准程序/cifar_ref_bytes.h") if arm["id"] != 0 else None,
            "weights_header_sha256": sha("01_设计源码/基准程序/cifar_int8.h"),
            "rtl_sha256": r.get("rtl_sha256"), "sim_sha256": r.get("sim_sha256"),
            "build_inputs": r.get("build_inputs"), "total_cycles": r.get("cycles"),
            "total_retired": r.get("retired"), "wall_s": r.get("wall_s"),
            "count_window": {"lo": hex(lo), "hi": hex(hi), "symbol": arm["symbol"]},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    except Exception as e:
        out = {"schema_version": 1, "arm": arm, "gate": "FAIL",
               "gate_problems": ["exception: %s" % str(e)[:500]],
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = os.path.join(RUNDIR, arm["name"] + ".json")
    write_json_atomic(path, out)
    out["archive"] = path.replace("\\", "/")
    out["archive_sha256"] = sha(path)
    print("ARM %-28s gate=%s cycles=%s inst=%s LVB=%s DOT=%s VMAC=%s glue=%s" %
          (arm["name"], out["gate"], out.get("metrics", {}).get("epv_cycles"),
           out.get("metrics", {}).get("epv_instret"),
           out.get("instruction_census", {}).get("lvb"),
           out.get("instruction_census", {}).get("dot8"),
           out.get("instruction_census", {}).get("vmac4"), out.get("scalar_glue")),
          flush=True)
    for problem in out["gate_problems"]:
        print("  PROBLEM:", problem, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", help="comma-separated arm ids; default all")
    ap.add_argument("--max-cyc", type=int, default=60000000)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="replace selected rows in an existing summary, preserve other arms")
    a = ap.parse_args()
    check = subprocess.run([sys.executable, "02_验证与工具/工具脚本/make_cifar_ref_bytes.py", "--check"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check.returncode != 0:
        raise SystemExit(check.stdout.decode("utf-8", "replace"))
    os.makedirs(RUNDIR, exist_ok=True)
    chosen = [x for x in ARMS if not a.arms or str(x["id"]) in a.arms.split(",")]
    if not chosen:
        raise SystemExit("no arms selected")
    rows = []
    for arm in chosen:
        path = os.path.join(RUNDIR, arm["name"] + ".json")
        if a.skip_existing and os.path.isfile(path):
            old = json.load(open(path, encoding="utf-8"))
            if old.get("gate") == "PASS":
                print("SKIP", arm["name"], flush=True)
                rows.append(old)
                continue
        rows.append(run_arm(arm, a.max_cyc))
    control = next((x for x in rows if x["arm"]["id"] == 0), None)
    for row in rows:
        if control and row is not control and row.get("metrics"):
            row["metrics"]["cycle_delta_vs_control_pct"] = round(
                100.0 * (row["metrics"]["epv_cycles"] / control["metrics"]["epv_cycles"] - 1), 4)
    passed = [x for x in rows if x.get("gate") == "PASS" and x.get("metrics")]
    candidates = [x for x in passed if x["arm"].get("role") not in ("tail", "validation")]
    best = min(candidates, key=lambda x: x["metrics"]["epv_cycles"]) if candidates else None
    summary = {
        "schema_version": 1, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "worktree": ROOT.replace("\\", "/"), "samples_required": 24,
        "arms": rows, "n_pass": len(passed), "n_total": len(rows),
        "best_arm": best["arm"]["name"] if best else None,
        "best_epv_cycles": best["metrics"]["epv_cycles"] if best else None,
        "note": "Every row is a real Verilator run; process exit 0 without a valid PASS row is FAIL.",
    }
    write_json_atomic(SUMMARY, summary)
    print("SUMMARY", SUMMARY.replace("\\", "/"), "pass=%d/%d best=%s" %
          (len(passed), len(rows), summary["best_arm"]))
    return 0 if len(passed) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
