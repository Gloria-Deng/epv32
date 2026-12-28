#!/usr/bin/env python3
"""Compare EPV32 configurations using the standard RTL simulator and bare-metal tests."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
import toolchain_env as tc_env

CONFIGURATIONS = {
    "A16": (16, 4, "dsp"),
    "S4": (4, 1, "dsp"),
    "L4": (4, 1, "lut"),
}
BENCHMARKS = {
    "epv_selftest": 8_000_000,
    "epv_profile": 1_000_000,
    "nn_bench": 20_000_000,
    "nn_cifar": 120_000_000,
}
CIFAR_CHECKS = {"LAYER_MISMATCH": 0, "PY_LAYER_MISMATCH": 0, "PY_LOGIT_MISMATCH": 0}


def stage_sources(workspace):

    for folder in ("01_设计源码/基准程序", "01_设计源码/固件运行库", "01_设计源码/固件运行库", "01_设计源码/固件运行库"):
        shutil.copytree(ROOT / folder, workspace / folder)
    for name in ("flow", "rtl", "tb"):
        (workspace / name).mkdir()
    for name in ("02_验证与工具/流程脚本/build_sim.sh", "02_验证与工具/流程脚本/rt.py", "02_验证与工具/流程脚本/atomic_json.py",
                 "02_验证与工具/仿真平台/epv32_trace_top.v", "02_验证与工具/仿真平台/sim_main.cpp"):
        shutil.copy2(ROOT / name, workspace / name)
    for path in (ROOT / "01_设计源码/处理器RTL").glob("epv32_*"):
        if path.suffix in (".v", ".vh"):
            shutil.copy2(path, workspace / "rtl" / path.name)


def run_benchmark(workspace, env, name, max_cycles):
    subprocess.run(
        [sys.executable, "-B", "02_验证与工具/流程脚本/rt.py", "bench", f"01_设计源码/基准程序/{name}.c",
         "--max-cyc", str(max_cycles), "--no-trace"],
        cwd=workspace, env=env, check=True)
    result_path = workspace / "results" / "sim" / f"{name}.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    uart = result["uart"]
    metrics = {key: int(value) for key, value in re.findall(
        r"(?m)^([A-Z][A-Z0-9_]*)(?:=|[ \t]+)(-?\d+)", uart)}
    if result["sim_rc"] != 0 or result["verdict"] != "PASS":
        raise RuntimeError(f"{name}: {result['verdict']} (simulator exit {result['sim_rc']})")
    if name.startswith("nn_cifar"):
        matches = ("CIF_NET_DONE" in uart and metrics["NSAMP"] > 0
                   and metrics["ARGMAX_REF_VS_EPV"] == metrics["NSAMP"]
                   and all(metrics.get(key) == value for key, value in CIFAR_CHECKS.items()))
        if not matches:
            raise RuntimeError(f"{name}: CIFAR-10 outputs differ")
    return {"verdict": result["verdict"], "cycles": result["cycles"],
            "retired": result["retired"], "metrics": metrics}


def compare_configuration(workspace, name):
    dot, req, multiplier = CONFIGURATIONS[name]
    parameters = ["-GMEM_SYNC=1", f"-GDOT_LANES={dot}", f"-GREQ_LANES={req}",
                  f'-GMUL_IMPL="{multiplier}"']
    env = os.environ.copy()
    for key in ("EPV32_SIM", "EPV32_CRT0", "EPV32_LD", "ASSERT", "COV"):
        env.pop(key, None)
    bash = tc_env.find_bash()
    verilator = tc_env.find_verilator_bin()
    env = tc_env.build_subprocess_env(env, include_verilator=True)
    env["GPARAMS"] = " ".join(parameters)
    env["FORCE"] = "1"
    print(f"{name}: {dot} dot lanes, {req} requantization lanes, multiplier={multiplier}", flush=True)
    rtl = sorted(str(path.relative_to(workspace)) for path in (workspace / "01_设计源码/处理器RTL").glob("*.v"))
    subprocess.run(
        [str(verilator), "--lint-only", "-Wall", "-Wno-UNUSED", "-Wno-DECLFILENAME",
         "-Wno-fatal", "-Irtl", "--top-module", "epv32_trace_top",
         *parameters, *rtl, "02_验证与工具/仿真平台/epv32_trace_top.v"],
        cwd=workspace, env=env, check=True)
    subprocess.run([str(bash), "02_验证与工具/流程脚本/build_sim.sh"], cwd=workspace, env=env, check=True)
    results = {bench: run_benchmark(workspace, env, bench, max_cycles)
               for bench, max_cycles in BENCHMARKS.items()}
    rows = {name: {"dot_lanes": dot, "requantization_lanes": req,
                   "multiplier": multiplier, "benchmarks": results}}
    if name == "A16":
        broadcast = run_benchmark(workspace, env, "nn_cifar_bcast16", BENCHMARKS["nn_cifar"])
        rows["C16"] = {"simulator": "A16", "benchmarks": {"nn_cifar_bcast16": broadcast}}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(CONFIGURATIONS), metavar="A16,S4,L4",
                        help="comma-separated simulator configurations (A16 also runs C16)")
    parser.add_argument("--output", type=Path, default=ROOT / "03_实验与结果/结构化记录/opt__dse__simulation.json")
    args = parser.parse_args()
    names = [name.strip() for name in args.arms.split(",")]
    unknown = [name for name in names if name not in CONFIGURATIONS]
    if unknown:
        parser.error("unknown configuration: " + ", ".join(unknown))
    rows = {}
    with tempfile.TemporaryDirectory(prefix="epv32_dse_") as temp:
        workspace = Path(temp)
        stage_sources(workspace)
        for name in dict.fromkeys(names):
            rows.update(compare_configuration(workspace, name))
    write_json_atomic(str(args.output), {"memory": {"read": "synchronous", "bytes": 256 * 1024},
                                    "configurations": rows})
    for name, row in rows.items():
        cifar = row["benchmarks"].get("nn_cifar") or row["benchmarks"]["nn_cifar_bcast16"]
        print(f"{name}: CIFAR-10 EPV cycles = {cifar['metrics']['EPV_CYC']}")
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
