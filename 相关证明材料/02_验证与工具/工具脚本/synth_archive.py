#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 flow/synth_*.ys 的 Yosys 统计汇成 results/synth/summary.json。"""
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
import hashlib
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic

LOGS = (("core_with_epv", "03_实验与结果/文本与日志/synth__core_epv.txt",   "epv32_core_epv"),
        ("core_no_epv",   "03_实验与结果/文本与日志/synth__core_noepv.txt", "epv32_core_noepv"),
        ("epv_unit_only", "03_实验与结果/文本与日志/synth__epv_only.txt",   "epv32_epv"))

DFF_RE = re.compile(r"^(?:\$_?[AS]DFF[\w]*|\$(?:adff|dff|dffsr|sdff|aldff)\w*)$")


def tool_version(path):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"Yosys [0-9][^\r\n]*", t)
    return m.group(0).strip() if m else "UNREADABLE_FROM_LOG"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def parse_stat(path, mod):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    parts = t.split("=== %s ===" % mod, 1)
    if len(parts) < 2:
        raise SystemExit("NO_STAT_SECTION module=%s file=%s" % (mod, path))
    d = {}


    for m in re.finditer(r"^\s+(\d+)\s+(\S.*\S)\s*$", parts[1], re.M):
        d[m.group(2)] = int(m.group(1))
    for k in ("cells", "wires", "wire bits"):
        if k not in d:
            raise SystemExit("STAT_KEY_ABSENT key=%s file=%s keys=%s"
                             % (k, path, sorted(d)[:8]))
        if d[k] == 0:
            raise SystemExit("STAT_EMPTY key=%s file=%s -- 统计为空不等于成功, "
                             "极可能是整块逻辑被当死代码删了" % (k, path))
    return d


def main():
    for _, f, _ in LOGS:
        if not os.path.isfile(f):
            raise SystemExit("MISSING_LOG %s -- 先跑 flow/synth_*.ys" % f)

    arms = {}
    for tag, f, mod in LOGS:
        d = parse_stat(f, mod)
        dff = sum(v for k, v in d.items() if DFF_RE.match(k))
        hist = {k: v for k, v in
                sorted(((a, b) for a, b in d.items() if a.startswith("$")),
                       key=lambda x: -x[1])[:15]}
        arms[tag] = {
            "cells": d["cells"],
            "wires": d["wires"],
            "wire_bits": d["wire bits"],
            "dff_cells": dff,
            "cell_histogram_top15": hist,
            "source_log": f.replace("\\", "/"),
        }
    if arms["core_with_epv"]["dff_cells"] == 0:
        raise SystemExit("DFF_COUNT_ZERO -- 计数模式没抓住触发器, 宁可退出也不写 0")

    c = arms["core_with_epv"]["cells"]
    n = arms["core_no_epv"]["cells"]
    u = arms["epv_unit_only"]["cells"]

    out = {
        "tool": tool_version("03_实验与结果/文本与日志/synth__core_epv.txt"),
        "scripts": ["02_验证与工具/流程脚本/synth_core_epv.ys", "02_验证与工具/流程脚本/synth_core_noepv.ys",
                    "02_验证与工具/流程脚本/synth_epv.ys",
                    "02_验证与工具/工具脚本/make_wrappers.py -> rtl/synth_wrappers.v",
                    "02_验证与工具/工具脚本/synth_archive.py (本文件)"],
        "arms": arms,
        "epv_unit_cells": u,
        "epv_net_overhead_cells": c - n,
        "epv_net_overhead_pct": round(100.0 * (c - n) / n, 1),
        "cross_check": {
            "unit_cells_lte_net_overhead": u <= (c - n),
            "residual_cells": (c - n) - u,
            "meaning": ("核的净增量应 >= 单独综合 EPV 单元的单元数, 差值就是核内"
                        "为它加的分派/冻结逻辑; 差值为负说明两次统计不是同一份 RTL"),
        },
        "scope_caveat": (
            "Yosys 通用单元计数, 未映射到任何器件工艺库: 这不是 LUT 数, 也不能"
            "被引成 LUT 数。PYNQ-Z2 的资源使用量与时序由 Vivado 实现报告给出。"),
        "not_included": (
            "主存 epv32_ram.v 是 65536 字异步读阵列, 任何 FPGA 都无法用 BRAM "
            "实现, 故不计入核面积; 256 KiB 按容量单独折算。"),
        "rtl_sha256": {f: sha(os.path.join("01_设计源码/处理器RTL", f))
                       for f in sorted(os.listdir("01_设计源码/处理器RTL"))
                       if f.endswith((".v", ".vh"))},
    }
    os.makedirs("03_实验与结果/results/synth", exist_ok=True)
    write_json_atomic("03_实验与结果/结构化记录/synth__summary.json", out)
    print("WROTE results/synth/summary.json")
    print("  tool       : %s" % out["tool"])
    print("  core+EPV   : %d cells (%d DFF)" % (c, arms["core_with_epv"]["dff_cells"]))
    print("  core no-EPV: %d cells" % n)
    print("  EPV unit   : %d cells" % u)
    print("  overhead   : +%d cells (+%.1f%%), residual %d"
          % (c - n, out["epv_net_overhead_pct"], out["cross_check"]["residual_cells"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
