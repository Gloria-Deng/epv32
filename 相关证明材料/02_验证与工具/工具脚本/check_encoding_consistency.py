#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_验证与工具/工具脚本/check_encoding_consistency.py -- EPV 编码三方一致性门禁。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import os
import re
import subprocess
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
import toolchain_env as tc_env
_tc_dir = tc_env.find_toolchain_dir()
TC   = str(_tc_dir) if _tc_dir else ""
_exe = ".exe" if os.name == "nt" else ""
CC   = str(tc_env.find_tool("riscv64-unknown-elf-gcc") or (os.path.join(TC, f"riscv64-unknown-elf-gcc{_exe}") if TC else f"riscv64-unknown-elf-gcc{_exe}"))
OD   = str(tc_env.find_tool("riscv64-unknown-elf-objdump") or (os.path.join(TC, f"riscv64-unknown-elf-objdump{_exe}") if TC else f"riscv64-unknown-elf-objdump{_exe}"))
MARCH, MABI = "rv32im_zicsr_zifencei", "ilp32"

OP_C0, OP_C1 = 0x0B, 0x2B


def die(msg):
    print("ENCODING_GATE_FAIL: " + msg)
    sys.exit(1)


def parse_rtl_table(path):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    tab = {}
    for m in re.finditer(r"`define\s+(EPV_F3_\w+)\s+(\d+)'d(\d+)", t):
        tab[m.group(1)] = (OP_C0, int(m.group(3)))
    for m in re.finditer(r"`define\s+(EPV_F7_\w+)\s+(\d+)'d(\d+)", t):
        tab[m.group(1)] = (OP_C1, int(m.group(3)))

    seen = {}
    for k, v in tab.items():
        if v in seen:
            die("rtl 表内部冲突: %s 与 %s 都是 %r" % (k, seen[v], v))
        seen[v] = k
    expected = int(re.search(r"`define\s+EPV_N_INSTR\s+(\d+)", t).group(1))
    if len(tab) != expected:
        die("RTL 定义了 %d 条，实际读取 %d 条" % (expected, len(tab)))
    return tab


def parse_iss_table(path):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    tab = {}


    for m in re.finditer(r"^\s*(EPV_F[37]_\w+(?:\s*,\s*EPV_F[37]_\w+)*\s*)"
                         r"=\s*([\d,\s]+)$", t, re.M):
        names = [x for x in re.findall(r"EPV_F[37]_\w+", m.group(1))]
        vals  = [int(x) for x in re.findall(r"\d+", m.group(2))]
        if len(names) != len(vals):
            line_no = t[:m.start()].count(chr(10)) + 1
            die("ISS 第 %d 行名字数 %d 与值数 %d 不符" % (line_no, len(names), len(vals)))
        for n, v in zip(names, vals):
            if n in tab:
                die("ISS 里 %s 被赋值两次 (%s 与 %s) —— 第二处会静默覆盖第一处"
                    % (n, tab[n], v))
            tab[n] = str(v)

    for m in re.finditer(r"^\s*(EPV_F[37]_\w+)\s*=\s*(\d+)\s*$", t, re.M):
        if m.group(1) in tab and tab[m.group(1)] != m.group(2):
            die("ISS 里 %s 两处不一致 (%s 与 %s)"
                % (m.group(1), tab[m.group(1)], m.group(2)))
        tab[m.group(1)] = m.group(2)
    if not tab:
        die("黄金 ISS 里没解析到任何 EPV_F*_ 常量 —— 是它改名了还是本门的正则过期了")
    return tab


def parse_vrf_words(path):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"(?:`define\s+EPV_VRF_WORDS|^\s*EPV_VRF_WORDS)\s*[= ]+\s*(\d+)",
                  t, re.M)
    if not m:
        die("没解析到 EPV_VRF_WORDS: " + path)
    return int(m.group(1))


def probe_c(tab):
    L = ['#include "epv32_hw.h"',
         "uint32_t v0[18] __attribute__((aligned(16)));",
         "void probe(void) {",
         "  uint32_t base = (uint32_t)(uintptr_t)v0;",
         "  uint32_t g = base;",
         "  uint32_t r;",
         "  uint32_t off = 4;"]
    for name in sorted(tab):


        vd, vs1, vs2 = 19, 18, 19
        if name == "EPV_F3_LVB":
            L.append("  epv_lvb(%d, off, g);" % vd)
        elif name == "EPV_F3_SVB":
            L.append("  epv_svb(%d, off, g);" % vd)
        elif name == "EPV_F3_MVX":
            L.append("  epv_mvx(%d, g);" % vd)
        elif name == "EPV_F3_XMV":
            L.append("  epv_xmv(r, %d); g += r;" % vs2)
        elif name == "EPV_F3_CFG":
            L.append("  epv_cfg(g);")
        elif name == "EPV_F3_CFGR":
            L.append("  epv_cfgr(r); g += r;")
        elif name == "EPV_F7_VDOT8":
            L.append("  epv_vdot8(r, %d, %d); g += r;" % (vs1, vs2))
        elif name == "EPV_F7_VDOT2T":
            L.append("  epv_vdot2t(%d, %d, %d);" % (vd, vs1, vs2))
        elif name == "EPV_F7_VMAC4S":
            L.append("  epv_vmac4s(%d, g, %d);" % (vd, vs2))
        elif name in ("EPV_F7_VREQ4", "EPV_F7_VREQ4_RELU", "EPV_F7_VADD8", "EPV_F7_VSUB8",
                      "EPV_F7_VMAX8", "EPV_F7_VMIN8", "EPV_F7_VMAC4"):
            L.append("  epv_%s(%d, %d, %d);" % (name[7:].lower(), vd, vs1, vs2))
        elif name in ("EPV_F7_VRELU8", "EPV_F7_VSRA4", "EPV_F7_VPOOL2"):
            L.append("  epv_%s(%d, %d);" % (name[7:].lower(), vd, vs1))
        elif name == "EPV_F7_VZERO":
            L.append("  epv_vzero(%d);" % vd)
        else:
            die("probe 覆盖不到 %s —— 新增指令必须同时新增一条探针调用" % name)
    L += ["  v0[0] = g;", "}"]
    return "\n".join(L) + "\n"


def tool_env():
    e = dict(os.environ)
    e["PATH"] = TC + os.pathsep + e.get("PATH", "")
    return e


def assembled_words(cfile):
    out = subprocess.run([CC, "-march=" + MARCH, "-mabi=" + MABI, "-O1",
                          "-I", os.path.join(ROOT, "01_设计源码/sw", "inc"),
                          "-c", cfile, "-o", cfile + ".o"],
                         capture_output=True, env=tool_env())
    if out.returncode != 0 or not os.path.isfile(cfile + ".o"):
        msg = out.stdout.decode("utf-8", "replace").strip()
        die("探针编译失败 rc=%d 产物存在=%s\n%s"
            % (out.returncode, os.path.isfile(cfile + ".o"), msg[-1500:] or "(工具零输出)"))
    d = subprocess.run([OD, "-d", cfile + ".o"], capture_output=True, env=tool_env())
    txt = d.stdout.decode("utf-8", "replace")
    got = {}
    for line in txt.splitlines():
        m = re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", line)
        if not m:
            continue
        w = int(m.group(1), 16)
        op = w & 0x7F
        if op not in (OP_C0, OP_C1):
            continue
        f3 = (w >> 12) & 7
        f7 = (w >> 25) & 0x7F
        key = (op, f3 if op == OP_C0 else f7)
        got[key] = got.get(key, 0) + 1
    if not got:
        die("反汇编里一条 CUSTOM0/CUSTOM1 都没有 —— 头文件被改坏, 或探针没编进 .text")
    return got


def main():
    mutate = "--selftest" in sys.argv
    rtl_p = os.path.join(ROOT, "01_设计源码/处理器RTL", "epv32_defs.vh")
    iss_p = os.path.join(ROOT, "02_验证与工具/仿真平台", "golden", "epv_iss.py")
    if not os.path.isfile(iss_p):
        die("黄金 ISS 不存在: %s —— 分母不该悄悄缩成两方" % iss_p)

    rtl = parse_rtl_table(rtl_p)
    iss = parse_iss_table(iss_p)
    rtl_vrf, iss_vrf = parse_vrf_words(rtl_p), parse_vrf_words(iss_p)
    if rtl_vrf != iss_vrf:
        die("VRF 深度不一致: RTL=%d ISS=%d" % (rtl_vrf, iss_vrf))
    words = assembled_words(write_probe(rtl))


    if mutate:
        victim = min(rtl, key=lambda k: (rtl[k][1] or 99, k))
        old = rtl[victim][1]
        rtl[victim] = (rtl[victim][0], old ^ 0x01)
        print("[selftest] 注入 %s: sel %d -> %d, 本门必须报红" % (victim, old, old ^ 1))


    bad = []
    for name, (op, sel) in sorted(rtl.items()):
        if name not in iss:
            bad.append("ISS 缺 %s" % name)
            continue
        iop = OP_C0 if name.startswith("EPV_F3_") else OP_C1
        try:
            isel = int(iss[name])
        except Exception:
            bad.append("ISS 的 %s 不是整数: %r" % (name, iss[name]))
            continue
        if (iop, isel) != (op, sel):
            bad.append("%s: RTL=(op=0x%02X,sel=%d) 而 ISS=(op=0x%02X,sel=%d)"
                       % (name, op, sel, iop, isel))

    for name in sorted(set(iss) - set(rtl)):
        bad.append("ISS 有而 RTL 表没有的名字: %s" % name)


    missing = []
    for name, (op, sel) in sorted(rtl.items()):
        if (op, sel) not in words:
            missing.append("%s (期望 op=0x%02X sel=%d)" % (name, op, sel))

    known = {(op, sel) for op, sel in rtl.values()}
    extra = [k for k in sorted(words) if k not in known]

    print("三方表条目: RTL=%d  ISS=%d  编译产物中 custom 字=%d (去重 %d), VRF=%d"
          % (len(rtl), len(iss), sum(words.values()), len(words), rtl_vrf))
    if bad or missing or extra:
        for x in bad:     print("  表不一致  ", x)
        for x in missing: print("  未被编译产物覆盖", x)
        for x in extra:   print("  头文件产出表中无的编码", x)
        die("共 %d 处" % (len(bad) + len(missing) + len(extra)))
    if mutate:
        die("--selftest 期望报红却没有: 注入后三方仍一致, 说明本门没在看注入的那张表")
    print("ENCODING_GATE_OK: %d 条 EPV 编码在 RTL 表 / 头文件机器码 / 黄金 ISS 三方一致"
          % len(rtl))
    return 0


def write_probe(tab):
    p = os.path.join(ROOT, "build", "enc_probe.c")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    io.open(p, "w", encoding="utf-8", newline="\n").write(probe_c(tab))
    return p


if __name__ == "__main__":
    sys.exit(main())
