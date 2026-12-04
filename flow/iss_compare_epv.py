#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flow/iss_compare_epv.py -- 把 EPV 扩展程序也接进「黄金 ISS ↔ RTL 逐条轨迹比对」

评审件 P2-3 要的是：17 条扩展不能只有「用例通过 + 探针逐项读数」，要升到
与 ISA 三套件同一档的「逐条轨迹一致」。它给的修法（"给 epv_iss.py 加 LVB/SVB"）
实测是错的——那份黄金模型早就实现了它们。真缺口在这里：比对器只吃 ISA 的 .S 套件。

**两个投影一起比**，因为 EPV 的两类副作用不一样：
  * R 线 (pc, rd, wdata)：计算类指令把结果写回通用寄存器（这正是本设计的卖点），
    所以 VDOT8/VREQ4/VRELU8/VMAX8/XMV/CFGR 这类会出现在这里；
  * S 线 (addr, wdata, be)：每笔**退休记录里可见**的 store。`SVB` 的四次总线拍
    在退休轨迹里是**看不见的**（它不驱动 idex_mem_write，o_tr_memwr=0，测试台
    不为它印 S 行 —— 见 epv_iss.py quirk 17 与 A.11 的仪器边界注记），所以 S 线
    只覆盖标量 store；SVB 的数据通路由 R 线传递性地覆盖（回读型程序把写进去的
    字节再读回来算），两侧的退休 store 序列因此 1:1 可比。

**每条扩展到底有没有被比对到**由指令字现场解码给出（不是由用例名字推）：
把被比对轨迹里的 pc 映射回 flat image 的那 4 个字节，按 CUSTOM0 看 funct3、
按 CUSTOM1 看 funct7，与 `rtl/epv32_defs.vh` 那张**编码唯一真源**表对上
（表由 check_encoding_consistency.parse_rtl_table 解析，本件不开第二份表）。
一条都没解出来就 raise —— 那说明这一趟比的还是普通整数指令，不该拿它当 EPV 证据。

不改动 flow/iss_compare.py：它把自己的 sha256 记进已认证的 results/isco/*.json
（comparator_sha256），动它就等于让三套件的归档指纹全部对不上。
"""
import io
import json
import os
import re
import struct
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "flow"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tb", "golden"))
import rt                                        # noqa: E402
import epv_iss                                   # noqa: E402
import check_encoding_consistency as ENC         # noqa: E402
from atomic_json import write_json_atomic         # noqa: E402

BASE = 0x80000000
# 地址图直接抄 rtl/epv32_defs.vh 的 `define ADDR_*（同一真源，改那里要改这里，
# 由本件 --selftest 里的"窗口不重叠"断言兜住）。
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

# 参与比对的 EPV 程序。nn_cifar 不在列：它整网 2,271,576 拍，超过仿真器
# 单程序窗口（max_cyc 300k 那一档），要它得先给这格单独放大窗口 —— 这件事
# 显式记在归档的 excluded 里，不静默省略。
PROGRAMS = [
    ("sw/bench/epv_selftest.c", "epv_selftest"),
    ("sw/bench/epv_directed.c", "epv_directed"),
    ("sw/bench/epv_mem_traps.S", "epv_mem_traps"),
    ("sw/bench/epv_bisect.c", "epv_bisect"),
    ("sw/bench/nn_bench.c", "nn_bench"),
    ("sw/bench/nn_net.c", "nn_net"),
    ("sw/bench/tmac_directed.c", "tmac_directed"),
]
EXCLUDED = {"nn_cifar": "整网 2.27e6 拍 > 本格仿真窗口；要并进来得先为本格单独放大 max_cyc"}
# epv_mem_traps 不参与 R/S/E/T/B 逐条同模型比较 (黄金 ISS 不建模 PMP/地址映射),
# 也不参与指令覆盖分母; 它只作为 RTL 精确陷入契约门 (RTL PASS + 8 次精确陷入 +
# 完整结束)。VDOT2T 由 tmac_directed 提供覆盖。
RTL_ONLY_TRAP_PROGRAMS = {
    "epv_mem_traps": "黄金 ISS 不建模 PMP/地址映射；RTL 精确陷入契约独立判定",
}


def decode_table():
    """{mnemonic: (opcode, kind, value)}，全部由 defs 那张表来。"""
    tab = ENC.parse_rtl_table(os.path.join(ROOT, "rtl", "epv32_defs.vh"))
    out = {}
    for key, (grp, sel) in tab.items():
        # EPV_F3_LVB / EPV_F7_MADD 之类：宏名后缀就是助记符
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
                    # 与 ISS 侧同一条规则: SYSC 的写是提交通道, 不进 S 投影
                    # (两侧都滤, 否则尾巴上恒差 epv_exit 那一笔)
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
    """逐条步进，同时把「退休时读的若是 RAM 之外的地址」那几条单独摘出来。

    为什么允许摘：UART/TIMER/SYSC 的读值由**器件自己推进到第几拍**决定，
    黄金模型没有周期精确的发送移位器，两侧同一个时刻读出不同的 busy 标志
    是模型边界，不是核与模型算得不一样。实测第一次分歧就是这样定位的：
    pc=0x80000094 是 `lw x15,0(x14)`，x14=0x9000_0004（UART 状态口），
    RTL 读 0、模型读 1。ISA 三套件比对里没有这一格，因为它们不轮询设备。
    摘出来的条数与地址全部进归档，一条都不静默吞掉；被摘的如果是 RAM 地址，
    那就不算设备读，分歧照判 —— 所以这块豁免盖不住真正的算错。
    """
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
            # 设备读**不摘**。上一版把它从 ISS 侧摘掉而 RTL 侧还在，两条序列
            # 立刻错一位，first divergence 就变成"同一条指令的下一条"
            # （实测 RTL pc=0x80000094 对 ISS pc=0x80000098，rd/wdata 全相同）——
            # 那是在比相位，不是在比值。现在只登记它是设备读，用于给分歧定性。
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
                # 只有**非零**的 SYSC 写才是退出通道（COMMIT 寄存器）；
                # 早先版本见 SYSC 写就停，把配置写当成提交，ISS 少走一个数量级
                # —— 症状是 RTL 2342 条退休对 ISS 227 条。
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
    """被比对到的 EPV 指令 -> 退休次数。从轨迹里的 pc 回指指令字现场解码。"""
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
    # 6M 步预算: CYCLE MODEL v2 之后 ISS 会像硬件一样在 UART 忙等里轮询退休,
    # 步数 ~1.1x 退休数 (nn_net 实测 4.12M 步 / 3.75M 退休); 旧的 4M 会把
    # nn_net 掐死在 max_steps 上, 症状是 ISS 侧轨迹被截短。
    elf, binf, _ = rt.build_elf(name, [os.path.join(ROOT, src)])
    syms = rt.symbols(elf)
    # 这些用例一趟里含基线/扩展/宽精度多臂，总拍数是百万级；沿用 ISA 套件的
    # 300k 窗口会把 RTL 侧截断（实测 rtl_verdict=TIMEOUT、RTL 退休数反而少于
    # 模型侧），那之后再比"哪一侧多几条"毫无意义。
    res = rt.run_sim(name, binf, syms, max_cyc=8_000_000,
                     aname=name + TAG)
    r = {"verdict": rt.verdict(res)[0]}
    tp = os.path.join(ROOT, "results", "trace", name + TAG + ".txt")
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
            # first_div 在一侧序列已尽时返回 len(短侧): 这时 aa[idx] 越界。
            # 这不是仪器错, 是"一侧先没了"这个事实本身, 如实记进上下文。
            rtl_ctx = aa[idx] if idx < len(aa) else "RTL侧已尽(%d条)" % len(aa)
            iss_ctx = bbseq[idx] if idx < len(bbseq) else "ISS侧已尽(%d条)" % len(bbseq)
            row[key + "_context"] = "RTL %r vs ISS %r" % (rtl_ctx, iss_ctx)
    return row


def coverage_gate_problems(seen, tab):
    """Hard N/N gate, N 取编码表自己的长度; program-level agreement is not a substitute.

    分母跟编码表走: 表多一条 (VDOT2T) 也要跟着要求它被跑到。
    """
    p = []
    n = len(tab)
    missing = sorted(set(tab) - set(seen))
    if len(seen) != n or missing:
        p.append("EPV coverage %d/%d missing=%s" % (len(seen), n, missing))
    return p


# 注入夹具清单 (fixture_claims 按模块级具名清单现算 selftest 末行分母):
# 11 条与 selftest 实跑逐条对应。
EPV_SELFTEST_CASES = ["R_projection_bites", "S_projection_bites",
                      "missing_store_bites", "E_vector_state_bites",
                      "missing_epv_retirement_bites", "B_svb_beat_bites",
                      "T_precise_trap_bites", "positive_projection_control",
                      "nop_image_has_zero_epv", "coverage_n_minus_1_rejected",
                      "coverage_full_accepted"]


def selftest(tab, img_path=None):
    """五投影扰动 + 正对照 + 覆盖率反对照 + N-1 覆盖门注入。"""
    real = os.path.join(ROOT, "results", "trace", "epv_selftest" + TAG + ".txt")
    if not os.path.isfile(real):
        print("EPV_SELFTEST_SETUP: 先跑一次 python flow/iss_compare_epv.py 生成基准轨迹")
        return 1
    a, s, e, t, b = read_rtl(real)
    if len(a) < 20 or len(s) < 5:
        print("EPV_SELFTEST_FAIL: 基准轨迹太短 R=%d S=%d" % (len(a), len(s)))
        return 1
    fake = b"\x13\x00\x00\x00" * (len(e) + 1)
    seen = dict((k, 1) for k in list(tab)[:-1])       # 故意少跑最后一条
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
    cov_problems = coverage_gate_problems(seen, tab)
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
                           ROOT, "tb", "golden", "epv_iss.py")),
                       "comparator_sha256": rt.sha16(os.path.abspath(__file__)),
                       "encoding_table_sha256": rt.sha16(os.path.join(
                           ROOT, "rtl", "epv32_defs.vh")),
                       "how_to_read": "门禁只认 rtl_sha256 == 当前工作树 的那一份归档"}}
    d = os.path.join(ROOT, "results", "isco_probe")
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