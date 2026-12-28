#!/usr/bin/env python3
"""Lint the weight buffer and the complete top with the feature enabled."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
import sys
sys.path.insert(0, str(ROOT / "flow"))
import toolchain_env as tc_env
MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
           "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", type=Path, default=HERE / "rtl")
    parser.add_argument("--verilator", type=Path, default=tc_env.find_verilator_bin())
    parser.add_argument("--tag", default="candidate")
    args = parser.parse_args()
    rtl = args.rtl.resolve()
    env = tc_env.build_subprocess_env(
        {"VERILATOR_ROOT": tc_env.find_verilator_root(args.verilator) or str(args.verilator.parent.parent / "share/verilator")},
        include_verilator=True,
    )
    commands = {
        "wbuf36": [str(args.verilator), "--lint-only", "-Wall", "-Wno-fatal",
                   "--top-module", "epv32_wbuf36", str(rtl / "epv32_wbuf36.v")],
        "top": [str(args.verilator), "--lint-only", "-Wall", "-Wno-fatal",
                "--top-module", "epv32_pynq_top", "-DEPV_WBUF36_ENABLE", "-DEPV_ENABLE_VREQ4_RELU",
                f"-I{rtl}", *(str(rtl / name) for name in MODULES), str(rtl / "epv32_wbuf36.v")],
    }
    results = {}
    for name, command in commands.items():
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=300)
        log = HERE / "logs" / f"lint_{args.tag}_{name}.txt"
        log.write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
        results[name] = {"returncode": proc.returncode, "log": str(log.relative_to(ROOT))}
        print(name, proc.returncode, log)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    (HERE / f"lint_{args.tag}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
