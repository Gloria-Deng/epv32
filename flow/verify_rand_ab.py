#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flow/verify_rand_ab.py -- reproducible attribution/A-B for the REM/0 debt.

Three negative arms are mandatory:
  1. mutate RTL back to REM/0 = abs(dividend), require a retirement divergence;
  2. mutate the golden ISS the same way, require the symmetric divergence;
  3. revive the old unterminated stimulus shape, require the completion guard
     to reject its identical truncated prefix.

The production random gate remains 1 corner + 12 seeds x 220 ops.  The
120-op seed-20260926 program and the tiny REM program are reproducers only.
"""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tb", "golden"))
import rt
import iss_compare
import epv_iss
import rand_trace
from atomic_json import write_json_atomic

OUT = os.path.join(ROOT, "results", "opt", "verify")
BUILD = os.path.join(ROOT, "build", "verify_ab")
TC = r"E:\msys64\ucrt64\bin"
VERILATOR = os.path.join(TC, "verilator_bin.exe")


def sha(path):
    return hashlib.sha256(io.open(path, "rb").read()).hexdigest()


def build_mutant_sim():
    os.makedirs(BUILD, exist_ok=True)
    src = io.open(os.path.join(ROOT, "rtl", "epv32_muldiv.v"), encoding="utf-8").read()
    old = "is_rem_r ? dvnd_raw : 32'hFFFF_FFFF"
    new = "is_rem_r ? dvnd_abs : 32'hFFFF_FFFF"
    if src.count(old) != 1:
        raise RuntimeError("REM mutation anchor hits=%d" % src.count(old))
    mut = os.path.join(BUILD, "epv32_muldiv_mut.v")
    io.open(mut, "w", encoding="utf-8", newline="\n").write(src.replace(old, new))
    mdir = os.path.join(BUILD, "sim_mut")
    env = dict(os.environ)
    env["PATH"] = TC + os.pathsep + env.get("PATH", "")
    env["VERILATOR_ROOT"] = "E:/msys64/ucrt64/share/verilator"
    files = ["rtl/epv32_soc.v", "rtl/epv32_core.v", "rtl/epv32_alu.v",
             "rtl/epv32_rf.v", mut, "rtl/epv32_epv.v", "rtl/epv32_csr.v",
             "rtl/epv32_ram.v", "tb/epv32_trace_top.v", "tb/sim_main.cpp"]
    cmd = [VERILATOR, "--cc", "--exe", "--build", "-j", "4",
           "--Mdir", mdir, "-I" + os.path.join(ROOT, "rtl"),
           "-CFLAGS", "-O2 -std=c++17 -I" + os.path.join(ROOT, "rtl"),
           "-Wall", "-Wno-DECLFILENAME", "-Wno-UNUSED", "-Wno-fatal",
           "--top-module", "epv32_trace_top", "--x-assign", "0",
           "--x-initial", "0", "--trace"] + files + ["-o", "epv32sim_mut"]
    p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=600)
    log = os.path.join(OUT, "rand_rtl_mutation_build.log")
    io.open(log, "wb").write(p.stdout)
    exe = os.path.join(mdir, "epv32sim_mut.exe")
    if p.returncode or not os.path.isfile(exe):
        raise RuntimeError("mutant build failed rc=%d log=%s" % (p.returncode, log))
    return exe, mut


def run_rtl(name, binf, sim):
    old = rt.SIM
    rt.SIM = sim
    try:
        syms = rt.symbols(os.path.join(ROOT, "build", "elf", name + ".elf"))
        r = rt.run_sim(name, binf, syms, max_cyc=300_000,
                       aname=name + "_verifyab")
        tr = iss_compare.rtl_trace(os.path.join(ROOT, "results", "trace",
                                                name + "_verifyab.txt"))
        return tr, r
    finally:
        rt.SIM = old


def run_iss(binf, mutated=False):
    original = epv_iss.ISS.muldiv
    if mutated:
        def old_rem0(op, a, b):
            a, b = epv_iss.u32(a), epv_iss.u32(b)
            if op == 6 and b == 0:
                return abs(epv_iss.s32(a)) & epv_iss.MASK32
            return original(op, a, b)
        epv_iss.ISS.muldiv = staticmethod(old_rem0)
    try:
        tr, info = iss_compare.iss_trace(binf, 0x80001000, max_steps=400_000)
        return tr, info
    finally:
        epv_iss.ISS.muldiv = staticmethod(original)


def witness_map(binf):
    """Map every retirement PC to decoded operands; pick negative REM/0."""
    img = io.open(binf, "rb").read()
    iss = epv_iss.ISS(enable_epv=True)
    iss.reset(0x80000000)
    iss.load_image(0x80000000, img)
    out = {}
    for _ in range(400_000):
        pc = iss.pc & 0xFFFFFFFF
        w = iss._fetch(pc)
        d = iss._decode(w)
        a, b = iss._x(d.rs1), iss._x(d.rs2)
        if d.is_md and d.md_op == 6 and b == 0 and epv_iss.s32(a) < 0:
            out[pc] = {"pc": pc, "instr": w, "mnemonic": "rem",
                       "rs1": d.rs1, "rs1_value": a,
                       "rs2": d.rs2, "rs2_value": b,
                       "correct": a, "old_bug": abs(epv_iss.s32(a)) & 0xFFFFFFFF}
        try:
            iss.step()
        except epv_iss.SimHalt:
            break
    return out


def first_witness(trace, witnesses):
    for idx, rec in enumerate(trace):
        if rec[0] in witnesses:
            return idx, witnesses[rec[0]]
    return None, None


def div_row(a, b):
    idx = iss_compare.first_divergence(a, b)
    return {"index": idx,
            "rtl": a[idx] if idx is not None and idx < len(a) else None,
            "iss": b[idx] if idx is not None and idx < len(b) else None}


def legacy_stimulus(text):
    text = text.replace("  li gp, 1                 /* TEST_PASSFAIL: nonzero TESTNUM selects pass */\n", "")
    start = text.index("rl_1: nop")
    end = text.index("  TEST_PASSFAIL", start)
    tail = text[start:end].strip() + "\n"
    return text[:start] + text[end:].rstrip() + "\n" + tail


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(BUILD, exist_ok=True)
    t0 = time.time()
    seed_text = rand_trace.gen_program(20260926, 120)
    min_text = rand_trace._wrap(0, 1,
        "  li x21, -0x54321\n  li x22, 0\n  rem x17, x21, x22", "rl_0: nop")
    srcs = {}
    for name, text in (("ab_seed120", seed_text), ("ab_rem_min", min_text),
                       ("ab_legacy_truncated", legacy_stimulus(seed_text))):
        src = os.path.join(BUILD, name + ".S")
        io.open(src, "w", encoding="utf-8", newline="\n").write(text)
        elf, binf, _ = rt.build_elf(name, [src], link_env_ld=True)
        srcs[name] = (src, elf, binf)

    rows = {}
    witnesses = {}
    for name in ("ab_seed120", "ab_rem_min"):
        _src, _elf, binf = srcs[name]
        base_r, base_sim = run_rtl(name, binf, rt.SIM)
        base_i, base_info = run_iss(binf, mutated=False)
        wm = witness_map(binf)
        wi, w = first_witness(base_r, wm)
        if w is None:
            raise RuntimeError("no negative REM/0 witness in " + name)
        witnesses[name] = dict(w, r_line_index=wi)
        rows[name] = {"baseline": div_row(base_r, base_i),
                      "baseline_complete": rand_trace.termination_ok({
                          "rtl_verdict": rt.verdict(base_sim)[0],
                          "rtl_stop": base_sim.get("stop_reason"),
                          "iss_stop": base_info["reason"],
                          "rtl_commits": len(base_r), "iss_commits": len(base_i)})}

    mutant, mutsrc = build_mutant_sim()
    for name in ("ab_seed120", "ab_rem_min"):
        binf = srcs[name][2]
        mut_r, mut_sim = run_rtl(name, binf, mutant)
        good_i, _ = run_iss(binf, mutated=False)
        good_r, _ = run_rtl(name, binf, rt.SIM)
        bad_i, bad_info = run_iss(binf, mutated=True)
        rtl_div = div_row(mut_r, good_i)
        iss_div = div_row(good_r, bad_i)
        rows[name]["rtl_mutation"] = rtl_div
        rows[name]["iss_mutation"] = iss_div
        rows[name]["rtl_mutation_fired"] = rtl_div["index"] == witnesses[name]["r_line_index"]
        rows[name]["iss_mutation_fired"] = iss_div["index"] == witnesses[name]["r_line_index"]
        rows[name]["mutated_rtl_stop"] = mut_sim.get("stop_reason")
        rows[name]["mutated_iss_stop"] = bad_info["reason"]

    name = "ab_legacy_truncated"
    binf = srcs[name][2]
    old_r, old_sim = run_rtl(name, binf, rt.SIM)
    old_i, old_info = run_iss(binf, mutated=False)
    old_row = {"compared_agree": iss_compare.first_divergence(old_r, old_i) is None,
               "rtl_stop": old_sim.get("stop_reason"), "iss_stop": old_info["reason"],
               "rtl_commits": len(old_r), "iss_commits": len(old_i),
               "trace_complete": rand_trace.termination_ok({
                   "rtl_verdict": rt.verdict(old_sim)[0],
                   "rtl_stop": old_sim.get("stop_reason"),
                   "iss_stop": old_info["reason"],
                   "rtl_commits": len(old_r), "iss_commits": len(old_i)})}
    rows[name] = old_row

    problems = []
    for name in ("ab_seed120", "ab_rem_min"):
        r = rows[name]
        if not r["baseline_complete"] or r["baseline"]["index"] is not None:
            problems.append(name + " baseline not complete")
        if not r["rtl_mutation_fired"]:
            problems.append(name + " RTL mutation did not hit witness")
        if not r["iss_mutation_fired"]:
            problems.append(name + " ISS mutation did not hit witness")
    if not rows["ab_legacy_truncated"]["compared_agree"]:
        problems.append("legacy stimulus did not reproduce the common truncated prefix")
    if rows["ab_legacy_truncated"]["trace_complete"]:
        problems.append("completion guard accepted truncated stimulus")

    out = {"what": "REM divide-by-zero RTL/ISS/stimulus attribution and A/B",
           "seed": 20260926, "reproducer_ops": 120,
           "production_gate": "1 corner + 12 seeds x 220 ops (unchanged)",
           "rows": rows, "witnesses": witnesses,
           "problems": problems, "all_ok": not problems,
           "wall_s": round(time.time() - t0, 1),
           "sources": {"rtl_sha256": rt.sim_provenance()["rtl_sha256"],
                       "simulator_sha256": sha(rt.SIM),
                       "golden_iss_sha256": sha(os.path.join(ROOT, "tb", "golden", "epv_iss.py")),
                       "mutated_rtl_sha256": sha(mutsrc),
                       "mutant_simulator_sha256": sha(mutant),
                       "generator_sha256": sha(os.path.join(ROOT, "flow", "rand_trace.py"))}}
    write_json_atomic(os.path.join(OUT, "rand_ab.json"), out)
    print("RAND_AB_%s witnesses=%d rtl_div=%d iss_div=%d truncated_rejected=%d problems=%d" % (
        "OK" if not problems else "FAIL", len(witnesses),
        sum(rows[n]["rtl_mutation_fired"] for n in witnesses),
        sum(rows[n]["iss_mutation_fired"] for n in witnesses),
        int(not rows["ab_legacy_truncated"]["trace_complete"]), len(problems)))
    for p in problems:
        print("RAND_AB_PROBLEM " + p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
