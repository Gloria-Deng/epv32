#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect independent simulation results and the archived PYNQ-Z2 run."""
from __future__ import print_function
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
from check_manual_claims import pynq_report


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(rel):
    p = ROOT / rel
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def command(argv, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(argv, cwd=str(ROOT), env=e, capture_output=True, timeout=60)
        return (p.stdout + p.stderr).decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return "UNAVAILABLE: %s" % exc


def source_hashes():
    names = []
    for dirname in ("rtl", "sw", "tb", "flow", "tools"):
        for p in (ROOT / dirname).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() in {
                    ".v", ".vh", ".sv", ".c", ".h", ".S", ".py", ".sh", ".ys", ".ld"}:
                names.append(p)
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
            for p in sorted(names)}


def main():
    matrix = load("03_实验与结果/结构化记录/matrix.json")
    epv = load("03_实验与结果/结构化记录/isco_probe__epv.json")
    synth = load("03_实验与结果/结构化记录/synth__summary.json")
    board_report = pynq_report(ROOT)
    nn_bench = load("03_实验与结果/结构化记录/nn_bench.json")
    nn_net = load("03_实验与结果/结构化记录/nn_net.json")
    cifar = load("03_实验与结果/结构化记录/cifar10_net.json")
    hashes = source_hashes()
    core = hashes.get("01_设计源码/处理器RTL/epv32_core.v", "")
    sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
    import toolchain_env as tc_env
    vbin = tc_env.find_verilator_bin()
    vroot = tc_env.find_verilator_root(vbin)
    rgcc = tc_env.find_tool("riscv64-unknown-elf-gcc") or Path("riscv64-unknown-elf-gcc")
    yosys_bin = tc_env.find_tool("yosys", "YOSYS") or Path(r"D:\yosys_build\bucrt\yosys.exe")
    tools = {
        "python": sys.version.split()[0],
        "verilator": command([str(vbin), "--version"],
                             {"VERILATOR_ROOT": vroot} if vroot else None),
        "riscv_gcc": command([str(rgcc), "--version"]).splitlines()[0],
        "yosys": command([str(yosys_bin), "-V"]),
    }
    anchors = {
        "async_control": {
            "memory": "ideal async 256 KiB; no cache; MEM_SYNC=0",
            "nn_bench": {k: nn_bench.get(k) for k in
                         ("ref_cycles", "epv_cycles", "speedup", "bit_exact_mismatches", "verdict")},
            "nn_net": {k: nn_net.get(k) for k in
                       ("ref_cycles", "epv_cycles", "speedup", "layer_mismatches", "bit_exact_per_layer", "verdict")},
            "cifar10": {k: cifar.get(k) for k in
                        ("nsamp", "ref_cycles", "epv_cycles", "speedup", "lane_efficiency_pct",
                         "layer_mismatches", "py_layer_mismatches", "py_logit_mismatches", "verdict")},
        },
    }
    out = {
        "schema": "epv32.optimization.baseline_v2.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent RTL simulation and archived PYNQ-Z2 console output",
        "official": {
            "source": "赛题/赛题全文.md",
            "weights": {"技术创新性": 25, "技术难度与实现完整度": 30,
                        "技术实际应用价值": 25, "软硬件方案展示": 20},
            "demo_limits": {"duration_s": 600, "bytes": 104857600},
            "final_presentation_limit_minutes": 20,
        },
        "tools": tools,
        "source_sha256": hashes,
        "source_sha256_head": core[:16],
        "matrix": {
            "archive": "03_实验与结果/结构化记录/matrix.json",
            "started_utc": matrix.get("started_utc"),
            "steps": matrix.get("steps"),
            "n_pass": matrix.get("n_pass"),
            "all_green": matrix.get("all_green"),
            "archive_rtl_sha256_head": matrix.get("rtl_sha256_head"),
            "current_rtl_sha256_head": core[:16],
            "valid_for_current_worktree": matrix.get("rtl_sha256_head") == core[:16],
        },
        "async_certification": {
            "epv_isco": {k: epv.get(k) for k in
                         ("epv_instructions_total", "epv_instructions_seen", "epv_never_compared", "all_agree")},
            "yosys": {k: synth.get(k) for k in
                      ("tool", "epv_unit_cells", "epv_net_overhead_cells", "epv_net_overhead_pct")},
        },
        "pynq_z2": {
            "board_run": board_report.relative_to(ROOT).as_posix() if board_report else None,
            "run_passed": board_report is not None,
        },
        "control_arm_anchors": anchors,
        "manual_boundaries": {
            "usb_power_meter": "not_measured",
            "real_microphone_camera": "not_connected",
            "upstream_pr_urls": [],
            "human_video": "not_recorded",
        },
    }
    dest = ROOT / "03_实验与结果/结构化记录/opt__baseline_v2.json"
    write_json_atomic(str(dest), out)
    print("BASELINE_V2_OK %s source_files=%d matrix_valid=%s" %
          (dest, len(hashes), out["matrix"]["valid_for_current_worktree"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
