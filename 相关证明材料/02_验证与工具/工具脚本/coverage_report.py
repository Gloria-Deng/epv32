#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""coverage_report.py -- 给「66 个程序全过」补上「且 RTL 被看到了多少」这一格。"""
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
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))

import rt                                              # noqa: E402

COV_DIR = os.path.join(ROOT, "build", "sim_cov")
COV_EXE = os.path.join(COV_DIR, "epv32sim_cov.exe")
OUT = os.path.join(ROOT, "03_实验与结果/results", "cov", "summary.json")
RTL_BUILT = ["epv32_soc.v", "epv32_core.v", "epv32_alu.v", "epv32_rf.v",
             "epv32_muldiv.v", "epv32_epv.v", "epv32_csr.v", "epv32_ram.v"]


REC = re.compile(r"^C\s+'(.*)'\s+(\d+)\s*$")


TYPES = ("line", "branch", "toggle", "user")


FIXTURE_NAMES = ("four_known_types_parse", "unknown_type_counted_unmatched",
                 "type_set_is_complete", "same_bucket_takes_max",
                 "merge_takes_per_key_max")


def sha16(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def parse_dat(path):
    out = {}
    unmatched = 0
    with io.open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#") or not line.strip():
                continue
            m = REC.match(line)
            if not m:
                unmatched += 1
                continue
            key, hits = m.group(1), int(m.group(2))
            toks = [t for t in re.split(r"[\x01\x02]", key) if t != ""]
            fields = {}
            for i in range(0, len(toks) - 1, 2):
                fields.setdefault(toks[i], toks[i + 1])
            typ = fields.get("t", "")
            if typ not in TYPES:
                unmatched += 1
                continue
            fn = fields.get("f", "?")
            if typ == "toggle":
                b = (fn, typ, fields.get("o", "?"))
            else:
                b = (fn, typ, "%s:%s" % (fields.get("l", "?"), fields.get("n", "?")))
            out[b] = max(out.get(b, 0), hits)
    parse_dat.unmatched = getattr(parse_dat, "unmatched", 0) + unmatched
    return out


def program_list():
    d = os.path.join(ROOT, "build", "elf")
    stems = {}
    for dp, _dn, fns in os.walk(d):
        for fn in fns:
            if fn.endswith((".bin", ".elf")):
                stems.setdefault(os.path.basename(fn)[:-4], {})[fn[-4:]] = \
                    os.path.join(dp, fn)
    pairs = sorted((s, v[".elf"], v[".bin"]) for s, v in stems.items()
                   if ".elf" in v and ".bin" in v)
    want = [p for p in pairs if p[0] in (
        "epv_selftest", "epv_bisect", "micro_bisect", "misalign_bisect",
        "nn_bench", "nn_net", "nn_cifar")]
    suites = [p for p in pairs if p[0].startswith(("rv32ui__", "rv32um__", "rv32mi__"))]
    return (want + suites) or pairs[:8]


def run_cov(binf, elf, dat, scratch):
    syms = rt.symbols(elf)
    env = dict(os.environ)
    env.update({"EPV_IMAGE": binf, "EPV_BASE": "0x80000000",
                "EPV_MAXCYC": "3000000",
                "EPV_RESULT": os.path.join(scratch, "r_%s.json" %
                                           os.path.basename(binf)),
                "EPV_TRACE": "", "EPV_TOHOST": str(syms.get("tohost", 0)),
                "EPV_COV": dat})
    p = subprocess.run([COV_EXE], env=env, capture_output=True, timeout=1800)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def merge(per_prog):
    tot = {}
    items = per_prog.values() if hasattr(per_prog, "values") else per_prog
    for d in items:
        for b, h in d.items():
            tot[b] = max(tot.get(b, 0), h)
    return tot


def stats(buckets):
    by_type = {}
    by_file = {}
    for (fn, typ, _loc), h in buckets.items():
        base = os.path.basename(fn.replace("\\", "/"))
        for d, k in ((by_type, (typ,)), (by_file, (base, typ))):
            slot = d.setdefault(k, [0, 0])
            slot[1] += 1
            if h > 0:
                slot[0] += 1
    return by_type, by_file


def selftest():
    import tempfile
    def rec(fields, hits):
        body = "".join("\x01%s\x02%s" % (k, v) for k, v in fields.items())
        return "C '%s' %d\n" % (body, hits)

    errs = []
    d = tempfile.mkdtemp(prefix="epvcovst_")
    p1 = os.path.join(d, "a.dat")
    with io.open(p1, "w", encoding="utf-8", newline="\n") as f:
        f.write("# SystemC::Coverage-3\n")
        for typ, extra in (("line", {"l": "10", "n": "3"}),
                           ("branch", {"l": "11", "n": "4"}),
                           ("toggle", {"l": "12", "n": "5", "o": "a[0]:0->1"}),
                           ("user", {"l": "13", "n": "6"})):
            fl = {"f": "rtl\\epv32_core.v", "t": typ, "page": "v_%s/x" % typ}
            fl.update(extra)
            f.write(rec(fl, 7))
        f.write(rec({"f": "rtl\\epv32_core.v", "t": "mystery_type_zz"}, 1))
    parse_dat.unmatched = 0
    b = parse_dat(p1)
    if len(b) != 4:
        errs.append("F1四种已知类型应解出 4 个 bucket, 实得 %d" % len(b))
    if getattr(parse_dat, "unmatched", 0) != 1:
        errs.append("F2未知类型应计 1 条 unmatched, 实得 %s"
                    % getattr(parse_dat, "unmatched", 0))
    kinds = set(k[1] for k in b)
    if kinds != {"line", "branch", "toggle", "user"}:
        errs.append("F3类型集合不全: %s" % sorted(kinds))

    p2 = os.path.join(d, "b.dat")
    with io.open(p2, "w", encoding="utf-8", newline="\n") as f:
        f.write(rec({"f": "x.v", "t": "line", "l": "1", "n": "1"}, 0))
        f.write(rec({"f": "x.v", "t": "line", "l": "1", "n": "1"}, 5))
    parse_dat.unmatched = 0
    b2 = parse_dat(p2)
    if b2.get(("x.v", "line", "1:1")) != 5:
        errs.append("F4同 bucket 两次记录应取 max, 实得 %s" % b2)
    tot = merge([{"a": 1}, {"a": 0, "b": 3}])
    if tot != {"a": 1, "b": 3}:
        errs.append("F5 merge 应取逐键 max, 实得 %s" % tot)
    for i, e in enumerate(errs, 1):
        sys.stdout.write("FAIL fixture%d %s\n" % (i, e))
    n = len(FIXTURE_NAMES)
    ok = n - len(errs)
    sys.stdout.write("COVERAGE_SELFTEST OK %d/%d\n" % (max(ok, 0), n))
    return 0 if ok == n else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="先重编覆盖率臂")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    if args.build or not os.path.isfile(COV_EXE):
        env = dict(os.environ)
        env["COV"] = "1"
        rc = subprocess.call(["bash", os.path.join(ROOT, "02_验证与工具/流程脚本", "build_sim.sh")],
                             cwd=ROOT, env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if rc != 0 or not os.path.isfile(COV_EXE):
            print("SETUP-FAIL cov build rc=%d exe=%s" % (rc, os.path.isfile(COV_EXE)))
            return 2

    scratch = tempfile.mkdtemp(prefix="epvcov_")
    progs = program_list()
    per_prog, missing = {}, []
    t0 = time.time()
    for stem, elf, b in progs:
        dat = os.path.join(scratch, "cov_%s.dat" % stem)
        try:
            run_cov(b, elf, dat, scratch)
        except subprocess.TimeoutExpired:
            missing.append((stem, "TIMEOUT"))
            continue
        if not os.path.isfile(dat):
            missing.append((stem, "NO_DAT"))
            continue
        per_prog[stem] = parse_dat(dat)
    if missing:
        print("SETUP-FAIL %d programs produced no coverage data: %s" % (
            len(missing), missing[:6]))
        return 2
    if not per_prog:
        print("SETUP-FAIL no program ran -- 分母塌了")
        return 2

    tot = merge(per_prog)
    if not tot:
        print("SETUP-FAIL 0 coverage buckets parsed -- 解析面塌了, 不是 0%% 覆盖")
        return 2
    by_type, by_file = stats(tot)
    single_best = max(sum(1 for h in d.values() if h > 0) for d in per_prog.values())
    merged_cov = sum(1 for h in tot.values() if h > 0)
    present = set(os.path.basename(f.replace("\\", "/")) for f, _t, _l in tot)
    absent = [m for m in RTL_BUILT if m not in present]

    per_type = {}
    for typ in TYPES:
        c, t = by_type.get((typ,), [0, 0])
        per_type[typ] = {"total": t, "covered": c,
                         "pct": round(100.0 * c / t, 2) if t else None}
    covered_line = by_type.get(("line",), [0, 0])
    rec = {
        "what": "覆盖率臂 (build/sim_cov) 对本批程序的 line/toggle 合并读数",
        "how_to_read": "bucket = (文件, 类型, 行或点位); 覆盖 = 该 bucket 的 hit 计数 > 0; "
                       "百分比由本件现算, 不由任何文档拄",
        "coverage_arm_binary_sha256_head": sha16(COV_EXE),
        "rtl_sha256": dict((k, v[:16]) for k, v in rt.sim_provenance()["rtl_sha256"].items()),
        "programs": sorted(per_prog),
        "buckets_total": len(tot),
        "buckets_covered": merged_cov,
        "by_type": per_type,
        "line": per_type["line"],
        "toggle": per_type["toggle"],
        "per_file": dict(("%s/%s" % k, {"buckets": v[1], "covered": v[0],
                                        "pct": round(100.0 * v[0] / v[1], 2) if v[1] else None})
                         for k, v in sorted(by_file.items())),
        "parser_unmatched_records": getattr(parse_dat, "unmatched", 0),
        "single_program_best_covered": single_best,
        "merge_gain": merged_cov - single_best,
        "absent_modules": absent,
        "wall_s": round(time.time() - t0, 1),
        "not": ["不是认证臂的读数: 覆盖率臂另建一份二进制, 它的周期数与面积都不进交付结论",
                "没有 functional coverage: 本包没有 covergroup, 这一格仍是空的"],
    }
    problems = []
    if absent:
        problems.append("ABSENT-MODULE %s 在 .dat 里一条 bucket 都没有" % absent)
    if rec["merge_gain"] <= 0:
        problems.append("NO-MERGE-GAIN 合并后 covered 不比最好那一发多 (gain=%d) "
                        "=> 这批程序里有装饰" % rec["merge_gain"])
    if not covered_line[1]:
        problems.append("NO-LINE-BUCKETS line 类型的 bucket 为 0 => --coverage-line 没生效")
    if rec["parser_unmatched_records"]:

        problems.append("PARSE-GAP %d 条记录没被解析" % rec["parser_unmatched_records"])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
    from atomic_json import write_json_atomic
    write_json_atomic(OUT, rec)

    for typ in TYPES:
        v = per_type[typ]
        print("%-7s %s/%s = %s%%" % (typ, v["covered"], v["total"], v["pct"]))
    print("merge_gain=%d  programs=%d  buckets=%d" % (
        rec["merge_gain"], len(per_prog), len(tot)))
    if problems:
        for p in problems:
            print("  - %s" % p)
        print("COVERAGE_FAILED problems=%d" % len(problems))
        return 1
    print("COVERAGE_OK programs=%d buckets=%d covered=%d line_pct=%s branch_pct=%s "
          "toggle_pct=%s absent_modules=0 unmatched=0" % (
              len(per_prog), len(tot), merged_cov, per_type["line"]["pct"],
              per_type["branch"]["pct"], per_type["toggle"]["pct"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
