#!/usr/bin/env python3
"""Build the day-13 weight-buffer candidate and stage both board overlays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY12 = HERE.parent / "day12_conv2_weight_buffer"
BASE = Path("E:/codexproject/epv32_day8_night12_base/image12")
FIRMWARE = Path("E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src")
VIVADO = Path("E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat")
BOARD = ROOT / "02_验证与工具/flow/pynq_z2/board_files"
WORK = Path("E:/codexproject/day13_board_work")
FORMAL = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz"
EXPECTED_FIRMWARE_SHA256 = "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b"
EXPECTED_INPUT_SHA256 = "a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_overlay(destination: Path, fpga_source: Path) -> None:
    if destination.exists():
        resolved = destination.resolve()
        if resolved.parent != (WORK / "overlays").resolve() or resolved.name not in ("formal", "candidate"):
            raise RuntimeError(f"refusing to replace unexpected directory: {destination}")
        shutil.rmtree(resolved)
    destination.mkdir(parents=True)
    for name in ("epv32_pynq.bit", "epv32_pynq.hwh"):
        shutil.copy2(fpga_source / name, destination / name)
    for name in ("cifar_input.txt", "cifar_input10.txt", "image.bin", "image10.bin", "kws.bin",
                 "kws_events.bin", "resident.bin"):
        shutil.copy2(FORMAL / name, destination / name)
    shutil.copy2(FIRMWARE / "firmware.bin", destination / "image10.bin")
    shutil.copy2(FIRMWARE / "firmware.bin", destination / "firmware.bin")


def build(force: bool) -> dict:
    if not VIVADO.is_file():
        raise RuntimeError(f"Vivado not found: {VIVADO}")
    firmware = FIRMWARE / "firmware.bin"
    if firmware.stat().st_size != 37100 or sha(firmware) != EXPECTED_FIRMWARE_SHA256:
        raise RuntimeError("current12 firmware does not match the accepted 37,100 B image")
    work = WORK / "vivado_candidate"
    if work.exists():
        resolved = work.resolve()
        if not force or resolved.parent != WORK.resolve() or resolved.name != "vivado_candidate":
            raise RuntimeError(f"refusing to replace existing build: {work}; use --force")
        shutil.rmtree(resolved)
    shutil.copytree(BASE, work)
    src = work / "src"
    for name in ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
                 "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh",
                 "epv32_wbuf36.v"):
        shutil.copy2(DAY12 / "research_rtl" / name, src / name)
    shutil.copy2(DAY12 / "research_rtl/board/epv32_pynq_top.v", src / "epv32_pynq_top.v")
    for name in ("firmware.bin", "firmware.elf", "firmware_lo.mem", "firmware_hi.mem"):
        shutil.copy2(FIRMWARE / name, src / name)
    defs = src / "epv32_defs.vh"
    defines = "`define EPV_ENABLE_VREQ4_RELU\n`define EPV_WBUF36_ENABLE\n"
    defs.write_text(defines + defs.read_text(encoding="utf-8"), encoding="utf-8")
    command = [str(VIVADO), "-mode", "batch", "-nolog", "-nojournal",
               "-source", "build_overlay.tcl", "-tclargs", str(BOARD), "shared", "30.303", "4"]
    log = work / "vivado-build.txt"
    with log.open("wb") as output:
        proc = subprocess.run(command, cwd=work, stdout=output, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Vivado candidate failed with exit code {proc.returncode}; see {log}")
    required = ("epv32_pynq.bit", "epv32_pynq.hwh", "utilization_placed.rpt", "timing_summary_routed.rpt")
    for name in required:
        if not (work / name).is_file():
            raise RuntimeError(f"Vivado did not produce {name}")
    stage_overlay(WORK / "overlays/formal", FORMAL)
    stage_overlay(WORK / "overlays/candidate", work)
    reports = HERE / "vivado"
    reports.mkdir(exist_ok=True)
    for name in ("vivado-build.txt", "utilization_placed.rpt", "timing_summary_routed.rpt"):
        raw = (work / name).read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gb18030", errors="replace")
        (reports / name).write_text(text, encoding="utf-8")
    deliverables = HERE / "bitstream"
    deliverables.mkdir(exist_ok=True)
    for name in ("epv32_pynq.bit", "epv32_pynq.hwh"):
        shutil.copy2(work / name, deliverables / name)
    firmware_dir = HERE / "firmware"
    firmware_dir.mkdir(exist_ok=True)
    shutil.copy2(firmware, firmware_dir / "current12_image10.bin")
    input_dir = HERE / "inputs"
    input_dir.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem", input_dir / "image12.mem")
    util = (work / "utilization_placed.rpt").read_text(encoding="utf-8", errors="replace")
    timing = (work / "timing_summary_routed.rpt").read_text(encoding="utf-8", errors="replace")
    def one(pattern: str, text: str) -> float:
        match = re.search(pattern, text)
        if not match:
            raise RuntimeError(f"missing report field: {pattern}")
        return float(match.group(1))
    summary = timing.split("Design Timing Summary", 1)[1]
    row = re.search(r"\n\s*([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)\s+([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)", summary)
    if not row:
        raise RuntimeError("missing timing summary row")
    lutram_match = re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", util)
    period = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+([0-9.]+)\s+([0-9.]+)", timing)
    frequency = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+[0-9.]+\s+([0-9.]+)", timing)
    result = {
        "status": "built",
        "design": "shared",
        "vivado": str(VIVADO),
        "work_directory": str(work),
        "candidate_overlay": str(WORK / "overlays/candidate"),
        "formal_overlay": str(WORK / "overlays/formal"),
        "rtl_source": str(DAY12 / "research_rtl"),
        "candidate_rtl_sha256": sha(DAY12 / "research_rtl/epv32_wbuf36.v"),
        "firmware": str(firmware), "firmware_bytes": firmware.stat().st_size,
        "firmware_sha256": sha(firmware),
        "formal_bit_sha256": sha(FORMAL / "epv32_pynq.bit"),
        "candidate_bit_sha256": sha(work / "epv32_pynq.bit"),
        "slice_luts": int(one(r"\|\s*Slice LUTs\s*\|\s*(\d+)", util)),
        "slice_registers": int(one(r"\|\s*Slice Registers\s*\|\s*(\d+)", util)),
        "lut_as_distributed_ram": int(lutram_match.group(1)) if lutram_match else 0,
        "block_ram_tiles": int(one(r"\|\s*Block RAM Tile\s*\|\s*(\d+)", util)),
        "clock_period_ns": period, "clock_mhz": frequency,
        "wns_ns": float(row.group(1)), "whs_ns": float(row.group(5)),
        "max_frequency_mhz": 1000.0 / (period - float(row.group(1))),
    }
    (HERE / "build.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build(args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
