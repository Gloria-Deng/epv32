#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_验证与工具/流程脚本/iss_compare_epv.py -- 把 EPV 扩展程序也接进「黄金 ISS ↔ RTL 逐条轨迹比对」。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import json
import os
import re
import struct
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/工具脚本"))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/仿真平台", "golden"))
import rt                                        # noqa: E402
import epv_iss                                   # noqa: E402
import check_encoding_consistency as ENC         # noqa: E402
from atomic_json import write_json_atomic         # noqa: E402

BASE = 0x80000000


RAM_LO, RAM_HI = 0x8000_0000, 0x8003_FFFF
DEV_WINDOWS = ((0x9000_0000, 0x9000_FFFF, "UART"),
               (0x9001_0000, 0x9001_FFFF, "TIMER"),
               (0x9002_0000, 0x9002_FFFF, "SYSC"))
OP_LOAD, OP_STORE = 0x03, 0x23
RLINE = re.compile(r"^R\s+([0-9a-fA-F]{8})\s+(\d+)\s+([0-9a-fA-F]{8})\s*$")
SLINE = re.compile(r"^S\s+([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+(\d+)\s*$")
ELINE = re.compile(r"^E\s+([0-9a-fA-F]{8})\s+(\d+)\s+(\d+)\s+"
                   r"([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+"
                   r"([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+(\d+)\s+"
                   r"([0-9a-fA-F]{8})\s*$")
TLINE = re.compile(r"^T\s+([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+"
                   r"([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s*$")
BLINE = re.compile(r"^B\s+([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+(\d+)\s*$")
TAG = "_epvisco"


PROGRAMS = [
    ("01_设计源码/基准程序/epv_selftest.c", "epv_selftest"),
    ("01_设计源码/基准程序/epv_vmac4s_selftest.c", "epv_vmac4s_selftest"),
    ("01_设计源码/基准程序/epv_directed.c", "epv_directed"),
    ("01_设计源码/基准程序/epv_mem_traps.S", "epv_mem_traps"),
    ("01_设计源码/基准程序/epv_bisect.c", "epv_bisect"),
    ("01_设计源码/基准程序/nn_bench.c", "nn_bench"),
    ("01_设计源码/基准程序/nn_net.c", "nn_net"),
    ("01_设计源码/基准程序/tmac_directed.c", "tmac_directed"),
]
EXCLUDED = {"nn_cifar": "整网 2.27e6 拍 > 本格仿真窗口；要并进来得先为本格单独放大 max_cyc"}


OPTIONAL_COVERAGE_EXCLUSIONS = {
    "VREQ4_RELU": "generic simulation build does not define EPV_ENABLE_VREQ4_RELU; production PYNQ build and widened-kernel A/B cover it",
}


RTL_ONLY_TRAP_PROGRAMS = {
    "epv_mem_traps": "黄金 ISS 不建模 PMP/地址映射；RTL 精确陷入契约独立判定",
}


def decode_table():
    tab = ENC.parse_rtl_table(os.path.join(ROOT, "01_设计源码/处理器RTL", "epv32_defs.vh"))
    out = {}
    for key, (grp, sel) in tab.items():

        name = key.split("_", 2)[-1]
        kind = "funct3" if key.startswith("EPV_F3_") else "funct7"
        out[name] = (grp, kind, sel)
    if len(out) < 17:
        raise SystemExit("EPV_COVER_FAIL: 编码表只解析到 %d 条" % len(out))
    return out


def classify(word, tab):
    op = word & 0x7F
    for name, (grp, kind, sel) in tab.items():
        if op != grp:
            continue
        if kind == "funct3" and ((word >> 12) & 7) == sel:
            return name
        if kind == "funct7" and ((word >> 25) & 0x7F) == sel:
            return name
    return None


def read_rtl(path):
    r, s, e, t, b = [], [], [], [], []
    with io.open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            line = ln.strip()
            m = RLINE.match(line)
            if m:
                r.append((int(m.group(1), 16), int(m.group(2)),
                          int(m.group(3), 16)))
                continue
            m = SLINE.match(line)
            if m:
                a = int(m.group(1), 16)
                if dev_of(a) == "SYSC":


                    continue
                s.append((a, int(m.group(2), 16), int(m.group(3))))
                continue
            m = ELINE.match(line)
            if m:
                e.append((int(m.group(1), 16), int(m.group(2)), int(m.group(3)),
                          int(m.group(4), 16), int(m.group(5), 16),
                          int(m.group(6), 16), int(m.group(7), 16),
                          int(m.group(8)), int(m.group(9), 16)))
                continue
            m = TLINE.match(line)
            if m:
                t.append(tuple(int(x, 16) for x in m.groups()))
                continue
            m = BLINE.match(line)
            if m:
                b.append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))))
    return r, s, e, t, b


def dev_of(addr):
    for lo, hi, nm in DEV_WINDOWS:
        if lo <= addr <= hi:
            return nm
    return None


def imm_i(w):
    v = (w >> 20) & 0xFFF
    return v - 4096 if v & 0x800 else v


def run_iss(binf, tohost, max_steps):
    img = io.open(binf, "rb").read()
    iss = epv_iss.ISS(enable_epv=True)
    iss.reset(BASE)
    iss.load_image(BASE, img)
    r, s, e, t, b = [], [], [], [], []
    masked = {}
    dev_pcs = set()
    steps = 0
    reason = "max_steps"
    while steps < max_steps:
        steps += 1
        pc0 = iss.pc & 0xFFFFFFFF
        w0 = iss.ram.get((pc0 - BASE) >> 2, 0) or 0
        rs1_val = iss.regs[(w0 >> 15) & 31] if (w0 & 0x7F) == OP_LOAD else None
        try:
            sr = iss.step()
        except epv_iss.SimHalt as h:
            reason = "halt:%d" % (h.value if h.value is not None else -1)
            break
        if sr.retired and sr.rd is not None:


            tup = (sr.pc & 0xFFFFFFFF, sr.rd, sr.wdata & 0xFFFFFFFF)
            r.append(tup)
            if rs1_val is not None:
                dev = dev_of(u32m(rs1_val + imm_i(w0)))
                if dev:
                    masked[dev] = masked.get(dev, 0) + 1
                    dev_pcs.add(sr.pc & 0xFFFFFFFF)
        if sr.retired and sr.epv:
            vwr = len(sr.vregs_written)
            vd = sr.vregs_written[0] if vwr else 0
            vv = iss.vregs[vd] if vwr else 0
            e.append((sr.pc & 0xFFFFFFFF, int(vwr), int(vd),
                      (vv >> 96) & 0xFFFFFFFF, (vv >> 64) & 0xFFFFFFFF,
                      (vv >> 32) & 0xFFFFFFFF, vv & 0xFFFFFFFF,
                      int(sr.vcfg_written), iss.vcfg & 0xFFFFFFFF))
        if sr.trap is not None:
            t.append((sr.trap.pc & 0xFFFFFFFF, sr.trap.mcause & 0xFFFFFFFF,
                      sr.trap.tval & 0xFFFFFFFF, sr.trap.target & 0xFFFFFFFF))
        for (ba, bd, bbe) in (sr.bus_stores or []):
            b.append((ba & 0xFFFFFFFF, bd & 0xFFFFFFFF, bbe))
        for (a, d2, be) in (sr.stores or []):
            s2 = (a & 0xFFFFFFFF, d2 & 0xFFFFFFFF, be)
            dev = dev_of(a)
            if dev == "SYSC" and d2:


                reason = "sysc_commit:%d" % d2
                continue
            if dev == "SYSC":
                continue
            s.append(s2)
        if tohost and (iss._ram_peek(tohost) or 0) != 0:
            reason = "tohost"
            break
    return r, s, e, t, b, {"steps": steps, "reason": reason,
                  "image_bytes": len(img), "device_reads": masked,
                  "device_read_pcs": sorted(dev_pcs)}, img


def u32m(v):
    return v & 0xFFFFFFFF


def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def coverage(rtl_r, img, tab):
    hits = {}
    for rec in rtl_r:
        pc = rec[0]
        off = (pc - BASE) >> 2
        if off < 0 or (off + 1) * 4 > len(img):
            continue
        w = struct.unpack_from("<I", img, off * 4)[0]
        nm = classify(w, tab)
        if nm:
            hits[nm] = hits.get(nm, 0) + 1
    return hits


def compare_one(src, name, tab, max_steps=6_000_000):


    elf, binf, _ = rt.build_elf(name, [os.path.join(ROOT, src)])
    syms = rt.symbols(elf)


    res = rt.run_sim(name, binf, syms, max_cyc=8_000_000,
                     aname=name + TAG)
    r = {"verdict": rt.verdict(res)[0]}
    tp = os.path.join(ROOT, "03_实验与结果/results", "trace", name + TAG + ".txt")
    if not os.path.isfile(tp):
        raise SystemExit("EPV_COVER_FAIL: %s 没产出轨迹文件 %s" % (name, tp))
    ar, asv, ae, at, ab = read_rtl(tp)
    br, bs, be, bt, bb, info, img = run_iss(binf, syms.get("tohost", 0), max_steps)
    dr, ds = first_div(ar, br), first_div(asv, bs)
    de, dt, db = first_div(ae, be), first_div(at, bt), first_div(ab, bb)
    cov = coverage(ae, img, tab)
    cov_iss = coverage(be, img, tab)
    complete = (r.get("verdict") == "PASS" and
                (info["reason"] == "tohost" or info["reason"] == "halt:0" or
                 info["reason"] == "sysc_commit:0"))
    row = {"test": name, "src": src,
           "rtl_commits": len(ar), "iss_commits": len(br),
           "rtl_stores": len(asv), "iss_stores": len(bs),
           "rtl_epv_records": len(ae), "iss_epv_records": len(be),
           "rtl_traps": len(at), "iss_traps": len(bt),
           "rtl_epv_bus_beats": len(ab), "iss_epv_bus_beats": len(bb),
           "rtl_verdict": r.get("verdict"), "iss_stop": info["reason"],
           "terminated_complete": complete,
           "device_reads": info["device_reads"],
           "device_reads_total": sum(info["device_reads"].values()),
           "agree_reg": dr is None, "agree_store": ds is None,
           "agree_epv": de is None, "agree_trap": dt is None,
           "agree_epv_bus": db is None,
           "epv_retirements": len(ae),
           "epv_distinct": len(cov), "epv_by_mnemonic": cov,
           "iss_epv_by_mnemonic": cov_iss}
    if dr is not None:
        row["reg_divergence_index"] = dr
        row["reg_divergence_is_device_read"] = (
            (ar[dr][0] in set(info["device_read_pcs"]))
            or (dr < len(br) and br[dr][0] in set(info["device_read_pcs"])))
        row["reg_context"] = "RTL %r vs ISS %r" % (ar[dr], br[dr] if dr < len(br) else None)
    if ds is not None:
        row["store_divergence_index"] = ds
        row["store_context"] = "RTL %r vs ISS %r" % (asv[ds], bs[ds] if ds < len(bs) else None)
    for key, idx, aa, bbseq in (("epv", de, ae, be), ("trap", dt, at, bt),
                                ("epv_bus", db, ab, bb)):
        if idx is not None:
            row[key + "_divergence_index"] = idx


            rtl_ctx = aa[idx] if idx < len(aa) else "RTL侧已尽(%d条)" % len(aa)
            iss_ctx = bbseq[idx] if idx < len(bbseq) else "ISS侧已尽(%d条)" % len(bbseq)
            row[key + "_context"] = "RTL %r vs ISS %r" % (rtl_ctx, iss_ctx)
    return row


def coverage_gate_problems(seen, tab, exclusions=()):
    p = []
    n = len(tab)
    missing = sorted(set(tab) - set(seen))
    required_missing = sorted(set(missing) - set(exclusions))
    if required_missing:
        p.append("EPV coverage %d/%d missing=%s" % (len(seen), n, required_missing))
    return p


EPV_SELFTEST_CASES = ["R_projection_bites", "S_projection_bites",
                      "missing_store_bites", "E_vector_state_bites",
                      "missing_epv_retirement_bites", "B_svb_beat_bites",
                      "T_precise_trap_bites", "positive_projection_control",
                      "nop_image_has_zero_epv", "coverage_n_minus_1_rejected",
                      "coverage_full_accepted"]


def selftest(tab, img_path=None):
    real = os.path.join(ROOT, "03_实验与结果/results", "trace", "epv_selftest" + TAG + ".txt")
    if not os.path.isfile(real):
        print("EPV_SELFTEST_SETUP: 先跑一次 python flow/iss_compare_epv.py 生成基准轨迹")
        return 1
    a, s, e, t, b = read_rtl(real)
    if len(a) < 20 or len(s) < 5:
        print("EPV_SELFTEST_FAIL: 基准轨迹太短 R=%d S=%d" % (len(a), len(s)))
        return 1
    fake = b"\x13\x00\x00\x00" * (len(e) + 1)
    seen = dict((k, 1) for k in list(tab)[:-1])
    qa = list(a); qa[3] = (qa[3][0], qa[3][1], qa[3][2] ^ 1)
    qs = list(s); qs[1] = (qs[1][0], qs[1][1], qs[1][2] ^ 0xF)
    qe = list(e); qe[0] = qe[0][:3] + (qe[0][3] ^ 1,) + qe[0][4:]
    qb = list(b); qb[0] = (qb[0][0], qb[0][1] ^ 1, qb[0][2])
    t0 = [(0x80000000, 5, 0x80000001, 0x80000040)]
    t1 = [(0x80000000, 7, 0x80000001, 0x80000040)]
    checks = list(zip(EPV_SELFTEST_CASES, (
        first_div(a, qa) == 3,
        first_div(s, qs) == 1,
        first_div(s, s[:-1]) == len(s) - 1,
        first_div(e, qe) == 0,
        first_div(e, e[:-1]) == len(e) - 1,
        first_div(b, qb) == 0,
        first_div(t0, t1) == 0,
        first_div(a, list(a)) is None and first_div(e, list(e)) is None,
        not coverage(e, fake, tab),
        bool(coverage_gate_problems(seen, tab)),
        not coverage_gate_problems(dict((k, 1) for k in tab), tab))))
    ok = sum(1 for _n, passed in checks if passed)
    for name, passed in checks:
        if not passed:
            print("EPV_SELFTEST_FAIL " + name)
    print("EPV_SELFTEST_OK %d/%d" % (ok, len(checks)))
    return 0 if ok == len(checks) else 1


def main():
    os.chdir(ROOT)
    tab = decode_table()
    if "--selftest" in sys.argv:
        return selftest(tab)
    t0 = time.time()
    rows = []
    for src, name in PROGRAMS:
        row = compare_one(src, name, tab)
        rows.append(row)
        print("%-14s R=%-6d/%-6d %s  S=%-6d/%-6d %s  EPV退休=%-6d 不同指令=%d/%d "
              "设备读豁免=%d %s"
              % (name, row["rtl_commits"], row["iss_commits"],
                 "AGREE" if row["agree_reg"] else "DIV",
                 row["rtl_stores"], row["iss_stores"],
                 "AGREE" if row["agree_store"] else "DIV",
                 row["epv_retirements"], row["epv_distinct"], len(tab),
                 row["device_reads_total"], row["device_reads"]))
    cmp_rows = [x for x in rows if x["test"] not in RTL_ONLY_TRAP_PROGRAMS]
    trap_rows = [x for x in rows if x["test"] in RTL_ONLY_TRAP_PROGRAMS]
    trap_contract_ok = (len(trap_rows) == len(RTL_ONLY_TRAP_PROGRAMS)
                        and all(x["rtl_verdict"] == "PASS"
                                and x["rtl_traps"] == 8
                                and x["terminated_complete"] for x in trap_rows))
    ok_r = sum(1 for x in cmp_rows if x["agree_reg"])
    ok_s = sum(1 for x in cmp_rows if x["agree_store"])
    ok_e = sum(1 for x in cmp_rows if x["agree_epv"])
    ok_t = sum(1 for x in cmp_rows if x["agree_trap"])
    ok_b = sum(1 for x in cmp_rows if x["agree_epv_bus"])
    complete = sum(1 for x in cmp_rows if x["terminated_complete"])
    seen, iss_seen = {}, {}
    for x in cmp_rows:
        for k, v in x["epv_by_mnemonic"].items():
            seen[k] = seen.get(k, 0) + v
        for k, v in x["iss_epv_by_mnemonic"].items():
            iss_seen[k] = iss_seen.get(k, 0) + v
    prov = rt.sim_provenance()
    cov_problems = coverage_gate_problems(seen, tab, OPTIONAL_COVERAGE_EXCLUSIONS)
    if seen != iss_seen:
        cov_problems.append("RTL/ISS EPV mnemonic coverage differs")
    all_agree = (ok_r == len(cmp_rows) and ok_s == len(cmp_rows)
                 and ok_e == len(cmp_rows) and ok_t == len(cmp_rows)
                 and ok_b == len(cmp_rows) and complete == len(cmp_rows)
                 and trap_contract_ok and not cov_problems and len(cmp_rows) > 0)
    out = {"suite": "epv", "n_tests": len(rows),
           "address_windows": {"ram": [RAM_LO, RAM_HI],
                               "devices": [[a, b, c] for a, b, c in DEV_WINDOWS]},
           "n_agree_reg": ok_r, "n_agree_store": ok_s,
           "n_agree_epv": ok_e, "n_agree_trap": ok_t, "n_agree_epv_bus": ok_b,
           "n_complete": complete, "n_comparable": len(cmp_rows),
           "n_rtl_only_trap": len(trap_rows), "trap_contract_ok": trap_contract_ok,
           "rtl_only_trap_programs": RTL_ONLY_TRAP_PROGRAMS,
           "all_agree": all_agree,
           "epv_instructions_total": len(tab),
           "epv_instructions_seen": len(seen),
           "epv_seen": seen,
           "epv_never_compared": sorted(set(tab) - set(seen)),
           "coverage_exclusions": OPTIONAL_COVERAGE_EXCLUSIONS,
           "iss_epv_seen": iss_seen,
           "coverage_problems": cov_problems,
           "wall_s": round(time.time() - t0, 1),
           "excluded_programs": EXCLUDED,
           "projections": {"R": "retired && rd!=0 && reg-write, both sides",
                           "S": "每笔已提交 store 的 (addr, wdata, be)",
                           "E": "每个 EPV 退休: vd/128bit 向量写 + post-vcfg",
                           "T": "精确陷入: pc/mcause/mtval/target",
                           "B": "SVB 四个总线写拍: addr/wdata/be"},
           "rows": rows,
           "sources": {"rtl_sha256": prov["rtl_sha256"],
                       "simulator_sha256": prov["sim_sha256"],
                       "golden_iss_sha256": rt.sha16(os.path.join(
                           ROOT, "02_验证与工具/仿真平台", "golden", "epv_iss.py")),
                       "comparator_sha256": rt.sha16(os.path.abspath(__file__)),
                       "encoding_table_sha256": rt.sha16(os.path.join(
                           ROOT, "01_设计源码/处理器RTL", "epv32_defs.vh")),
                       "how_to_read": "门禁只认 rtl_sha256 == 当前工作树 的那一份归档"}}
    d = os.path.join(ROOT, "03_实验与结果/results", "isco_probe")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "epv.json")
    write_json_atomic(path, out)
    print("ISCO epv: R=%d/%d S=%d/%d E=%d/%d T=%d/%d B=%d/%d complete=%d/%d  "
          "EPV=%d/%d trap_contract=%s all_agree=%s -> results/isco_probe/epv.json"
          % (ok_r, len(cmp_rows), ok_s, len(cmp_rows), ok_e, len(cmp_rows),
             ok_t, len(cmp_rows), ok_b, len(cmp_rows), complete, len(cmp_rows),
             len(seen), len(tab), trap_contract_ok, all_agree))
    for problem in cov_problems:
        print("EPV_COVER_FAIL: " + problem)
    if cov_problems:
        return 2
    return 0 if all_agree else 1


if __name__ == "__main__":
    sys.exit(main())
