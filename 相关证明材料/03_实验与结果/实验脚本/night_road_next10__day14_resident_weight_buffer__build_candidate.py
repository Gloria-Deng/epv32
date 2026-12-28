#!/usr/bin/env python3
"""Build separate resident and independent weight-buffer bitstreams."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = Path("E:/codexproject/epv32_day8_night12_base/image12")
FIRMWARE = Path("E:/codexproject/epv32_enhanced_rebuild_20261207/current12/shared")
CURRENT10 = Path("E:/codexproject/day14_current10/shared")
FORMAL = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz"
VIVADO = Path("E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat")
BOARD = ROOT / "02_验证与工具/flow/pynq_z2/board_files"
RTL_ROOT = HERE / "rtl"
WORK = Path("E:/codexproject/day14_resident_weight_buffer")
INPUTS = ("cifar_input.txt", "cifar_input10.txt", "image.bin", "image10.bin", "kws.bin", "kws_events.bin")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranges(target):
    if target == "current10_resident":
        layout = json.loads((CURRENT10 / "resident_weight_layout.json").read_text(encoding="utf-8"))
        return [(layout["images"][name]["address"], layout["images"][name]["address"] + layout["images"][name]["bytes"])
                for name in ("image10", "image8")]
    if target == "independent":
        verified = json.loads((HERE / "layout_verification.json").read_text(encoding="utf-8"))
        item = verified["independent"]
        return [(item["address"], item["address"] + item["bytes"])]
    result = []
    layout = json.loads((FIRMWARE / "resident_weight_layout.json").read_text(encoding="utf-8"))
    for name in ("image10", "image8"):
        item = layout["images"][name]
        result.append((item["address"], item["address"] + item["bytes"]))
    return result


def stage_overlay(name, bit_source, firmware_source, input_source=FORMAL):
    destination = WORK / "overlays" / name
    if destination.exists():
        if destination.resolve().parent != (WORK / "overlays").resolve():
            raise RuntimeError(f"Unexpected staging directory: {destination}")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for filename in ("epv32_pynq.bit", "epv32_pynq.hwh"):
        shutil.copy2(bit_source / filename, destination / filename)
    for filename in INPUTS:
        shutil.copy2(input_source / filename, destination / filename)
    firmware_file = firmware_source if firmware_source.is_file() else firmware_source / "resident.bin"
    shutil.copy2(firmware_file, destination / "resident.bin")


def stage():
    stage_overlay("formal", FORMAL, FIRMWARE)
    stage_overlay("old_resident", FORMAL, HERE / "old_resident.bin")
    stage_overlay("resident", HERE / "bitstream/resident", FIRMWARE)
    stage_overlay("independent", HERE / "bitstream/independent", FIRMWARE)
    stage_overlay("current12_independent_formal", FORMAL, FIRMWARE)
    stage_overlay("current10_resident", HERE / "bitstream/current10_resident", CURRENT10, CURRENT10)
    stage_overlay("current10_resident_formal", FORMAL, CURRENT10, CURRENT10)
    stage_overlay("current10_independent_formal", FORMAL, CURRENT10, CURRENT10)
    print(f"Staged overlays under {WORK / 'overlays'}")


def build(target, force, result_root=None, no_stage=False):
    global RTL_ROOT
    result_root = result_root or HERE
    work = WORK / f"vivado_{target}"
    if force and work.exists():
        if work.resolve().parent != WORK.resolve() or work.name != f"vivado_{target}":
            raise RuntimeError(f"Unexpected build directory: {work}")
        shutil.rmtree(work)
    WORK.mkdir(parents=True, exist_ok=True)
    firmware = CURRENT10 if target == "current10_resident" else FIRMWARE
    image = (firmware / "resident.bin").read_bytes()
    if not (work / "epv32_pynq.bit").is_file():
        shutil.copytree(BASE, work)
        src = work / "src"
        for name in ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
                     "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh", "epv32_wbuf36.v"):
            shutil.copy2(RTL_ROOT / name, src / name)
        shutil.copy2(RTL_ROOT / "board/epv32_pynq_top.v", src / "epv32_pynq_top.v")
        if len(image) > 48 * 1024:
            raise RuntimeError("Resident firmware exceeds RAM")
        padded = image.ljust(48 * 1024, b"\0")
        for name, begin, end in (("lo", 0, 32 * 1024), ("hi", 32 * 1024, 48 * 1024)):
            (src / f"firmware_{name}.mem").write_text(
                "".join(f"{int.from_bytes(padded[i:i+4], 'little'):08x}\n" for i in range(begin, end, 4)), encoding="ascii")
        defs = src / "epv32_defs.vh"
        defs.write_text("`define EPV_ENABLE_VREQ4_RELU\n`define EPV_WBUF36_ENABLE\n" + defs.read_text(encoding="utf-8"), encoding="utf-8")
        top = src / "epv32_pynq_top.v"
        top_text = top.read_text(encoding="utf-8")
        for index, (start, end) in enumerate(ranges(target)):
            for suffix, value in (("BASE", start), ("END", end)):
                old = f"parameter [31:0] WBUF{index}_{suffix} = 32'd0"
                if top_text.count(old) != 1:
                    raise RuntimeError(f"Vivado parameter anchor changed: {old}")
                top_text = top_text.replace(old, f"parameter [31:0] WBUF{index}_{suffix} = 32'd{value}")
        top.write_text(top_text, encoding="utf-8")
        command = [str(VIVADO), "-mode", "batch", "-nolog", "-nojournal", "-source", "build_overlay.tcl",
                   "-tclargs", str(BOARD), "shared", "30.303", "4"]
        log = WORK / f"vivado-build-{target}.txt"
        with log.open("wb") as output:
            proc = subprocess.run(command, cwd=work, stdout=output, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"Vivado failed: {log}")
    reports = result_root / "vivado" / target
    reports.mkdir(parents=True, exist_ok=True)
    for name in (f"vivado-build-{target}.txt", "utilization_placed.rpt", "timing_summary_routed.rpt"):
        raw = ((WORK if name.startswith("vivado-build") else work) / name).read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gb18030", errors="replace")
        (reports / name).write_text(text, encoding="utf-8")
    bitstream = result_root / "bitstream" / target
    bitstream.mkdir(parents=True, exist_ok=True)
    for name in ("epv32_pynq.bit", "epv32_pynq.hwh"):
        shutil.copy2(work / name, bitstream / name)
    if not no_stage:
        shutil.copy2(firmware / "resident.bin", HERE / "resident.bin")
        shutil.copy2(firmware / "resident_weight_layout.json", HERE / "resident_weight_layout.json")
    util = (work / "utilization_placed.rpt").read_text(encoding="utf-8", errors="replace")
    timing = (work / "timing_summary_routed.rpt").read_text(encoding="utf-8", errors="replace")

    def one(pattern, text):
        match = re.search(pattern, text)
        if not match:
            raise RuntimeError(pattern)
        return float(match.group(1))

    summary = timing.split("Design Timing Summary", 1)[1]
    row = re.search(r"\n\s*([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)\s+([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)", summary)
    if not row:
        raise RuntimeError("Missing timing summary")
    period = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+([0-9.]+)\s+([0-9.]+)", timing)
    lutram = re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", util)
    result = {
        "status": "built", "target": target, "ranges": [
            {"base": f"0x{start:08X}", "end_exclusive": f"0x{end:08X}", "bytes": end - start}
            for start, end in ranges(target)],
        "design": "shared", "clock_period_ns": period,
        "wns_ns": float(row.group(1)), "whs_ns": float(row.group(5)),
        "max_frequency_mhz": 1000 / (period - float(row.group(1))),
        "slice_luts": int(one(r"\|\s*Slice LUTs\s*\|\s*(\d+)", util)),
        "slice_registers": int(one(r"\|\s*Slice Registers\s*\|\s*(\d+)", util)),
        "dsp_slices": int(one(r"\|\s*DSPs\s*\|\s*(\d+)", util)),
        "block_ram_tiles": int(one(r"\|\s*Block RAM Tile\s*\|\s*(\d+)", util)),
        "lut_as_distributed_ram": int(lutram.group(1)) if lutram else 0,
        "resident_bytes": len(image), "resident_sha256": sha(firmware / "resident.bin"),
        "bit_sha256": sha(work / "epv32_pynq.bit"), "work": str(work),
    }
    (result_root / f"build_{target}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    global WORK, VIVADO, FIRMWARE, CURRENT10, BASE, RTL_ROOT, BOARD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--firmware", type=Path, default=FIRMWARE)
    parser.add_argument("--current10", type=Path, default=CURRENT10)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--rtl-root", type=Path, default=RTL_ROOT,
                        help="production RTL tree; defaults to the day14 candidate for compatibility")
    parser.add_argument("--board-files", type=Path, default=BOARD)
    parser.add_argument("--vivado", type=Path, default=VIVADO)
    parser.add_argument("--target", choices=("resident", "independent", "current10_resident", "all"), default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stage-only", action="store_true", help="stage packaged bitstreams without Vivado")
    parser.add_argument("--result-root", type=Path, default=HERE,
                        help="write build summaries, reports and bitstreams here instead of the day14 directory")
    parser.add_argument("--no-stage", action="store_true", help="do not rewrite legacy day14 firmware and overlay files")
    args = parser.parse_args()
    FIRMWARE, CURRENT10, WORK, VIVADO, BASE, RTL_ROOT, BOARD = (
        args.firmware, args.current10, args.work_root, args.vivado, args.base, args.rtl_root, args.board_files)
    if args.stage_only:
        stage()
        return
    targets = ("resident", "independent", "current10_resident") if args.target == "all" else (args.target,)
    results = {target: build(target, args.force, args.result_root, args.no_stage) for target in targets}
    combined = {"status": "built", "targets": results}
    (args.result_root / "build.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    if not args.no_stage:
        stage()


if __name__ == "__main__":
    main()
