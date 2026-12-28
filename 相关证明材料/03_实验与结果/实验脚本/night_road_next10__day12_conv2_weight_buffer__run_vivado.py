#!/usr/bin/env python3
"""Build baseline and buffer candidate with identical firmware and constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = Path("E:/codexproject/epv32_day8_night12_base/image12")
FIRMWARE = Path("E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src")
VIVADO = Path("E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat")
BOARD = ROOT / "02_验证与工具/flow/pynq_z2/board_files"
TEMP = Path("E:/codexproject/day12_chip_work")


def build(tag: str, enabled: bool, firmware: Path, force: bool = False) -> None:
    work = TEMP / f"day12_wbuf36_vivado_{tag}"
    if work.exists():
        resolved = work.resolve()
        if (not force or resolved.parent != TEMP.resolve() or
                not resolved.name.startswith("day12_wbuf36_vivado_")):
            raise RuntimeError(f"refusing to overwrite existing build: {work}; use --force for this task's temp directory")
        shutil.rmtree(resolved)
    shutil.copytree(BASE, work)
    src = work / "src"
    for name in ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
                 "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh",
                 "epv32_wbuf36.v"):
        shutil.copy2(HERE / "research_rtl" / name, src / name)
    shutil.copy2(HERE / "research_rtl/board/epv32_pynq_top.v", src / "epv32_pynq_top.v")
    for name in ("firmware.bin", "firmware.elf", "firmware_lo.mem", "firmware_hi.mem"):
        shutil.copy2(firmware / name, src / name)
    defs = src / "epv32_defs.vh"
    defines = "`define EPV_ENABLE_VREQ4_RELU\n"
    if enabled:
        defines += "`define EPV_WBUF36_ENABLE\n"
    defs.write_text(defines + defs.read_text(encoding="utf-8"), encoding="utf-8")
    command = [str(VIVADO), "-mode", "batch", "-nolog", "-nojournal",
               "-source", "build_overlay.tcl", "-tclargs", str(BOARD), "cifar-adaptive", "30.303", "4"]
    log = work / "vivado-build.txt"
    with log.open("wb") as output:
        proc = subprocess.run(command, cwd=work, stdout=output, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Vivado {tag} failed; see {log}")
    destination = HERE / "vivado" / tag
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("vivado-build.txt", "utilization_placed.rpt", "timing_summary_routed.rpt"):
        source = work / name
        raw = source.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gb18030", errors="replace")
        (destination / name).write_text(text, encoding="utf-8")
    print(f"finished {tag}: {work}", flush=True)


def summarize() -> None:
    result = {}
    for tag in ("baseline", "candidate"):
        folder = HERE / "vivado" / tag
        util = (folder / "utilization_placed.rpt").read_text(encoding="utf-8", errors="replace")
        timing = (folder / "timing_summary_routed.rpt").read_text(encoding="utf-8", errors="replace")
        def one(pattern, text):
            match = re.search(pattern, text)
            if not match:
                raise RuntimeError(f"missing {pattern} in {tag}")
            return float(match.group(1))
        lut = one(r"\|\s*Slice LUTs\s*\|\s*(\d+)", util)
        ff = one(r"\|\s*Slice Registers\s*\|\s*(\d+)", util)
        bram = one(r"\|\s*Block RAM Tile\s*\|\s*(\d+)", util)
        lutram_match = re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", util)
        lutram = int(lutram_match.group(1)) if lutram_match else 0
        summary = timing.split("Design Timing Summary", 1)[1]
        row = re.search(r"\n\s*([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)\s+([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)", summary)
        if not row:
            raise RuntimeError(f"missing timing summary row in {tag}")
        wns, whs = float(row.group(1)), float(row.group(5))
        period = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+([0-9.]+)\s+([0-9.]+)", timing)
        frequency = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+[0-9.]+\s+([0-9.]+)", timing)
        version = re.search(r"Tool Version\s*:\s*([^\n|]+)", timing)
        device = re.search(r"\| Device\s*:\s*([^\n|]+)", timing)
        result[tag] = {"slice_luts": int(lut), "slice_registers": int(ff),
                       "lut_as_distributed_ram": lutram,
                       "block_ram_tiles": int(bram), "clock_period_ns": period,
                       "clock_mhz": frequency, "wns_ns": wns, "whs_ns": whs,
                       "max_frequency_mhz": 1000.0 / (period - wns),
                       "setup_slack_pct": 100.0 * wns / period,
                       "tool_version": version.group(1).strip() if version else None,
                       "device": device.group(1).strip() if device else None}
    result["delta_candidate_minus_baseline"] = {
        key: result["candidate"][key] - result["baseline"][key]
        for key in ("slice_luts", "slice_registers", "lut_as_distributed_ram", "block_ram_tiles", "wns_ns", "whs_ns", "max_frequency_mhz")}
    (HERE / "vivado/summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="replace only this task's verified E:/codexproject build directories")
    parser.add_argument("--firmware", type=Path, default=FIRMWARE,
                        help="directory containing firmware.bin/elf and firmware_lo/hi.mem")
    args = parser.parse_args()
    if not args.summarize_only:
        build("baseline", False, args.firmware, args.force)
        build("candidate", True, args.firmware, args.force)
    summarize()


if __name__ == "__main__":
    main()
