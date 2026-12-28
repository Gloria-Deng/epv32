#!/usr/bin/env python3
"""Synthesize epv32_wbuf36 alone and report inferred storage primitives."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK_ROOT = Path("E:/codexproject/day12_chip_work")
WORK = WORK_ROOT / "wbuf36_module_synth"
VIVADO = Path("E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not VIVADO.is_file():
        raise SystemExit(f"Vivado not found: {VIVADO}")
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        if not args.force:
            raise SystemExit(f"{WORK} exists; add --force")
        resolved = WORK.resolve()
        if resolved.parent != WORK_ROOT.resolve() or resolved.name != "wbuf36_module_synth":
            raise SystemExit(f"refusing unexpected path: {resolved}")
        shutil.rmtree(resolved)
    WORK.mkdir()
    rtl = HERE / "research_rtl/epv32_wbuf36.v"
    # Vivado 2026.1's Windows Tcl reader does not preserve UTF-8 Chinese paths.
    # Keep the Vivado input path ASCII and retain the original only in reports.
    rtl_work = WORK / "epv32_wbuf36.v"
    shutil.copy2(rtl, rtl_work)
    tcl = WORK / "synth.tcl"
    tcl.write_text(f"""create_project wbuf36_module_synth {str(WORK / 'project').replace(chr(92), '/')} -part xc7z020clg400-1 -force
read_verilog {rtl_work.as_posix()}
set_param general.maxThreads 1
synth_design -top epv32_wbuf36 -part xc7z020clg400-1 -mode out_of_context
report_utilization -file {str(WORK / 'utilization_synth.rpt').replace(chr(92), '/')}
""", encoding="utf-8")
    log = WORK / "vivado-module-synth.txt"
    command = [str(VIVADO), "-mode", "batch", "-nolog", "-nojournal", "-source", str(tcl)]
    with log.open("wb") as output:
        proc = subprocess.run(command, cwd=WORK, stdout=output, stderr=subprocess.STDOUT)
    reports = HERE / "reports/module_synth"
    reports.mkdir(parents=True, exist_ok=True)
    for name in ("vivado-module-synth.txt", "utilization_synth.rpt"):
        source = WORK / name
        if source.is_file():
            raw = source.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gb18030", errors="replace")
            (reports / name).write_text(text, encoding="utf-8")
    print(f"Vivado exit={proc.returncode}, work={WORK}")
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
