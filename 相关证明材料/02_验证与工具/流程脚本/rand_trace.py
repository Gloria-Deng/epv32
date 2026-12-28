#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_验证与工具/流程脚本/rand_trace.py -- 约束随机 RV32IM 指令流, 与黄金 ISS 逐条退休轨迹比对。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

OUT_DIR = os.path.join(ROOT, "03_实验与结果/results", "rand_trace")
SRC_DIR = os.path.join(ROOT, "build", "rand")

REGS = list(range(15, 25))
ALU_R = ["add", "sub", "and", "or", "xor", "sll", "srl", "sra", "slt", "sltu"]
ALU_I = ["addi", "andi", "ori", "xori", "slli", "srli", "srai", "slti", "sltiu"]
M_OP = ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"]
BR = ["beq", "bne", "blt", "bge", "bltu", "bgeu"]
U_IMM12 = [0, 1, -1, 0x7FF, -0x800, 0x123, -0x123]


def _imm(rng):
    if rng.random() < 0.35:
        return rng.choice(U_IMM12)
    return rng.randint(-2048, 2047)


def gen_program(seed, nops=220):
    rng = random.Random(seed)
    lines = []
    lbl = 0
    for i in range(nops):
        pick = rng.random()
        a, b, c = (rng.choice(REGS) for _ in range(3))
        if pick < 0.30:
            op = rng.choice(ALU_R)
            sh = (" , %d" % rng.randrange(0, 32)) if op in ("sll", "srl", "sra") else ""
            lines.append("  %s x%d, x%d, x%d%s" % (op, a, b, c, "") if not sh
                         else "  %s x%d, x%d, %d" % (op, a, b, rng.randrange(0, 32)))
        elif pick < 0.55:
            op = rng.choice(ALU_I)
            if op in ("slli", "srli", "srai"):
                lines.append("  %s x%d, x%d, %d" % (op, a, b, rng.randrange(0, 32)))
            else:
                lines.append("  %s x%d, x%d, %d" % (op, a, b, _imm(rng)))
        elif pick < 0.72:
            lines.append("  %s x%d, x%d, x%d" % (rng.choice(M_OP), a, b, c))
        elif pick < 0.84:
            lines.append("  li x%d, %d" % (a, _imm(rng)))
        elif pick < 0.90:
            lines.append("  lui x%d, 0x%x" % (a, rng.randrange(1, 0xFFFFF)))
        elif pick < 0.96:

            off = 4 * rng.randrange(0, 64)
            if rng.random() < 0.5:
                lines.append("  sw x%d, %d(x28)" % (a, off))
            else:
                lines.append("  lw x%d, %d(x28)" % (a, off))
        else:
            lbl += 1
            lines.append("  %s x%d, x%d, rl_%d" % (rng.choice(BR), b, c, lbl))
    body = "\n".join(lines)
    tail = "\n".join("rl_%d: nop" % (k + 1) for k in range(lbl))
    return _wrap(seed, nops, body, tail)


CORNER_BODY = "\n".join([
    "  div  x15, x21, x19",
    "  rem  x15, x21, x19",
    "  add  x15, x15, x20",
    "  remu x15, x18, x19",
    "  divu x15, x18, x19",
    "  rem  x15, x20, x19",
    "  div  x15, x18, x16",
    "  rem  x15, x18, x16",
    "  div  x15, x24, x21",
    "  rem  x15, x24, x21",
    "  mulh x15, x18, x16",
    "  mulhsu x15, x18, x16",
    "  mulhu x15, x18, x16",
])


def gen_corner_program():
    return _wrap(0, len(CORNER_BODY.splitlines()), CORNER_BODY, "rl_0: nop")


def _wrap(seed, nops, body, tail):
    return (
        "# 由 flow/rand_trace.py 生成 -- 不要手改; seed=%d nops=%d\n"
        "#include \"riscv_test.h\"\n"
        "#include \"test_macros.h\"\n\n"
        "RVTEST_RV32U\n"
        "RVTEST_CODE_BEGIN\n\n"
        "  la x28, scratch\n"
        "  li x15, 1\n  li x16, -1\n  li x17, 0x7fffffff\n  li x18, 0x80000000\n"
        "  li x19, 0\n  li x20, 0x12345\n  li x21, -0x54321\n  li x22, 32\n"
        "  li x23, 0xffffffff\n  li x24, 0xdeadbeef\n\n"
        "%s\n\n"
        "%s\n\n"
        "  li gp, 1                 /* TEST_PASSFAIL: nonzero TESTNUM selects pass */\n"
        "  TEST_PASSFAIL\n\n"
        "RVTEST_CODE_END\n\n"
        "  .data\n"
        "RVTEST_DATA_BEGIN\n"
        "  .align 6\n"
        "scratch:\n"
        "  .space 1024\n"
        "TEST_DATA\n"
        "RVTEST_DATA_END\n" % (seed, nops, body, tail))


def mnemonic_audit(text):
    allowed = set(ALU_R + ALU_I + M_OP + BR + ["li", "lui", "la", "sw", "lw",
                                               "nop", "j", "ret"])
    bad = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ".", "rv", "RVTEST", "rl_")) or ":" in s.split(" ")[0]:
            continue
        m = re.match(r"^([a-z][a-z0-9_]*)", s)
        if m and m.group(1) not in allowed:
            bad.append(m.group(1))
        if m and m.group(1) in ("sll", "srl", "sra", "slli", "srli", "srai"):
            sh = int(re.search(r",\s*(\d+)\s*$", s).group(1))
            if sh > 31:
                bad.append("shamt>31:" + s)
    return bad


def random_seeds(programs, seed0):
    return [seed0 + i for i in range(programs - 1)]


def rtl_verdict_from_archive(name, sim):
    if sim.get("stop_reason") != "TOHOST":
        return "TIMEOUT"
    tohost = int(str(sim.get("tohost_addr") or "0"), 0)
    if not tohost:
        return "TIMEOUT"
    last = None
    tp = os.path.join(ROOT, "03_实验与结果/results", "trace", name + "_isco.txt")
    if os.path.isfile(tp):
        with io.open(tp, encoding="utf-8", errors="replace") as f:
            for ln in f:
                m = re.match(r"S ([0-9a-f]+) ([0-9a-f]+) ", ln)
                if m and int(m.group(1), 16) == (tohost & ~3):
                    last = int(m.group(2), 16)
    return ("PASS" if last == 1 else "FAIL"), last


def termination_ok(r):
    return (r.get("rtl_verdict") == "PASS" and r.get("rtl_stop") == "TOHOST"
            and r.get("iss_stop") in ("tohost", "halt:0")
            and int(r.get("rtl_commits") or 0) > 0
            and r.get("rtl_commits") == r.get("iss_commits"))


def run(programs, nops, seed0):
    import iss_compare
    import rt
    os.makedirs(SRC_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, t0 = [], time.time()


    jobs = [("rand__corner", gen_corner_program(), -1)] + [
        ("rand__p%02d" % i, gen_program(seed0 + i, nops), seed0 + i)
        for i in range(programs)]
    n_jobs = len(jobs)
    for name, text, seed in jobs:
        src = os.path.join(SRC_DIR, name + ".S")
        io.open(src, "w", encoding="utf-8", newline="\n").write(text)
        bad = mnemonic_audit(text)
        if bad:
            rows.append({"test": name, "agree": False, "seed": seed,
                         "generator_violation": sorted(set(bad))[:6]})
            print("%s GENERATOR-VIOLATION %s" % (name, sorted(set(bad))[:6]))
            continue
        r = iss_compare.compare_one(src, name)
        simp = os.path.join(ROOT, "03_实验与结果/results", "sim", name + "_isco.json")
        sim = json.load(io.open(simp, encoding="utf-8")) if os.path.isfile(simp) else {}
        r["rtl_verdict"] = rtl_verdict_from_archive(name, sim)[0] if sim.get("stop_reason") else None
        r["rtl_stop"] = sim.get("stop_reason")
        r["rtl_retired"] = sim.get("retired", 0)
        r["seed"] = seed
        r["kind"] = "corner" if name == "rand__corner" else "random"
        r["trace_complete"] = termination_ok(r)
        r["compared_agree"] = r.get("agree", False)
        r["agree"] = bool(r.get("agree") and r["trace_complete"])
        rows.append(r)
        print("%s rtl=%-6d iss=%-6d %s" % (
            name, r["rtl_commits"], r["iss_commits"],
            "AGREE" if r["agree"] else "DIVERGE@" + str(r.get("first_divergence_index"))))
    agree = sum(1 for r in rows if r.get("agree"))
    retired = sum(int(r.get("rtl_commits") or 0) for r in rows)
    programs = n_jobs
    prov = {}
    try:
        import rt
        prov = rt.sim_provenance()
    except Exception as exc:
        prov = {"error": repr(exc)}
    out = {
        "what": "约束随机 RV32IM 指令流与黄金 ISS 的逐条退休轨迹比对",
        "not": ["不含非法编码与陷入路径的随机化: 那部分是 rv32mi 与手写探针在管"],
        "generator": "02_验证与工具/流程脚本/rand_trace.py",
        "comparator": "02_验证与工具/流程脚本/iss_compare.compare_one (唯一的逐条比对实现)",
        "programs": programs, "corner_programs": 1,
        "random_programs": programs - 1,
        "nops_per_program": nops, "seed_base": seed0,
        "seeds": random_seeds(programs, seed0),
        "seed_count": programs - 1,
        "n_agree": agree, "n_diverging": programs - agree,
        "retired_total": retired,
        "rtl_retired_total": sum(int(r.get("rtl_retired") or 0) for r in rows),
        "all_agree": agree == programs and programs > 0,
        "wall_s": round(time.time() - t0, 1),
        "rows": rows,
        "sources": {"rtl_sha256": prov.get("rtl_sha256"),
                    "simulator_sha256": prov.get("sim_sha256"),
                    "golden_iss_sha256": hashlib.sha256(io.open(
                        os.path.join(ROOT, "02_验证与工具/仿真平台", "golden", "epv_iss.py"),
                        "rb").read()).hexdigest(),
                    "how_to_read": "门禁只认 rtl_sha256 == 当前工作树 的那一份归档"},
    }
    io.open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8").write(
        json.dumps(out, indent=1, ensure_ascii=True))
    probs = []
    if programs < 2:
        probs.append("DENOM 只跑了 %d 则（至少要定向角例加一则随机）" % programs)
    if not any(r.get("kind") == "corner" and r.get("agree") for r in rows):
        probs.append("CORNER-NOT-AGREED 定向角例那则没通过（或根本没跑到）")
    if retired <= 0:
        probs.append("DENOM 退休指令总数为 0")
    if programs - agree:
        probs.append("DIVERGING %d 则不一致" % (programs - agree))
    truncated = [r.get("test") for r in rows if not termination_ok(r)]
    if truncated:
        probs.append("TRUNCATED-OR-NOT-PASS %s" % ",".join(truncated))
    if len(out["seeds"]) != programs - 1:
        probs.append("SEED-DENOM mismatch seeds=%d random=%d" %
                     (len(out["seeds"]), programs - 1))
    print("RAND_TRACE_%s programs=%d agree=%d diverging=%d retired=%d problems=%d" % (
        "OK" if not probs else "FAIL", programs, agree, programs - agree, retired,
        len(probs)))
    for m in probs:
        print("RAND_TRACE_PROBLEM " + m)
    return 0 if not probs else 1


FIXTURE_NAMES = ("seed_deterministic", "seed_changes_bytes", "env_skeleton_present",
                 "generated_passes_audit_p7", "generated_passes_audit_p8",
                 "audit_fires_on_illegal", "pass_flag_present", "forward_labels_in_text",
                 "truncated_prefix_rejected", "complete_run_accepted",
                 "seed_denominator_exact")


def selftest():
    a = gen_program(7, 120)
    b = gen_program(7, 120)
    c = gen_program(8, 120)
    checks = [
        ("seed_deterministic", a == b),
        ("seed_changes_bytes", a != c),
        ("env_skeleton_present",
         all(k in a for k in ("RVTEST_CODE_BEGIN", "TEST_PASSFAIL", "scratch:"))),
        ("generated_passes_audit_p7", not mnemonic_audit(a)),
        ("generated_passes_audit_p8", not mnemonic_audit(c)),

        ("audit_fires_on_illegal", bool(mnemonic_audit(c + "\n  slli x15, x16, 44\n  wfi\n"))),
        ("pass_flag_present", "li gp, 1" in a and "TEST_PASSFAIL" in a),
        ("forward_labels_in_text", a.index("rl_1: nop") < a.index("TEST_PASSFAIL")
         and a.index("rl_1: nop") < a.index("RVTEST_CODE_END")),
        ("truncated_prefix_rejected", not termination_ok({
            "rtl_verdict": "TIMEOUT", "rtl_stop": "MAXCYC",
            "iss_stop": "max_steps", "rtl_commits": 81, "iss_commits": 81})),
        ("complete_run_accepted", termination_ok({
            "rtl_verdict": "PASS", "rtl_stop": "TOHOST",
            "iss_stop": "tohost", "rtl_commits": 100, "iss_commits": 100})),
        ("seed_denominator_exact", random_seeds(13, 7) == list(range(7, 19))),
    ]
    assert [n for n, _ok in checks] == list(FIXTURE_NAMES), \
        "夹具名单与实际跑的条目不一致: %s vs %s" % (
            [n for n, _ok in checks], list(FIXTURE_NAMES))
    ok = 0
    for name, passed in checks:
        if passed:
            ok += 1
        else:
            print("FAIL %s" % name)
    print("RAND_TRACE_SELFTEST OK %d/%d" % (ok, len(FIXTURE_NAMES)))
    return 0 if ok == len(FIXTURE_NAMES) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=12)
    ap.add_argument("--ops", type=int, default=220)
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return run(args.programs, args.ops, args.seed)


if __name__ == "__main__":
    sys.exit(main())
