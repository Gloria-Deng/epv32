#!/usr/bin/env python3
"""Formal 20-VRF Icarus whole-firmware A/B for the 4x4 conv2 bias reuse.

Both arms use the same image12.mem, formal RTL and bench.  The simulation-only
RTL copy moves the mrun declaration above its first use for Icarus; no logic,
register width or formal source file is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v", "epv32_muldiv.v",
           "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
BASE_BENCH = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/ab_bench12.v"
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compatibility_rtl(out: Path) -> Path:
    destination = out / "rtl_icarus_compat"
    destination.mkdir(parents=True, exist_ok=True)
    names = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
             "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh")
    for name in names:
        shutil.copy2(ROOT / "rtl" / name, destination / name)
    (destination / "board").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "01_设计源码/rtl/board/epv32_pynq_top.v", destination / "board/epv32_pynq_top.v")
    path = destination / "epv32_epv.v"
    text = path.read_text(encoding="utf-8")
    old = "  reg          mrun;\n"
    anchor = "  wire [4:0]   mv_n    = i_rs2f;\n"
    assert text.count(old) == text.count(anchor) == 1
    text = text.replace(old, "").replace(anchor, old + anchor)
    path.write_text(text, encoding="utf-8", newline="\n")
    (destination / "COMPAT_NOTE.txt").write_text(
        "Derived simulation-only copy. Sole edit: move `reg mrun;` above first use for Icarus. "
        "The formal twenty-register logic is otherwise identical.\n", encoding="utf-8")
    return destination


def symbols(elf: Path):
    nm = Path(r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-nm.exe")
    output = subprocess.check_output([str(nm), "-S", str(elf)], text=True, encoding="utf-8")
    result = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 4:
            start = int(parts[0], 16)
            result[parts[3]] = (start, start + int(parts[1], 16))
    conv = [name for name in result if name.startswith("at_cifar10_int8_op_conv2.") and "without" not in name]
    assert len(conv) == 1, conv
    return result[conv[0]] + result["at_cifar10_int8_w_conv2"] + result["l1a"] + \
        result["at_cifar10_int8_m_conv2"] + result["at_cifar10_int8_b_conv2"]


def make_bench(out: Path) -> Path:
    bench = BASE_BENCH.read_text(encoding="utf-8")
    bench = bench.replace("  integer weight_words = 0, weight_events = 0;",
                          "  integer weight_words = 0, weight_events = 0;\n"
                          "  integer weight_lvb_issues = 0, bias_lvb_issues = 0, multiplier_lvb_issues = 0;")
    bench = bench.replace("  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;",
                          "  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;\n"
                          "  reg [31:0] bias_start, bias_end;")
    bench = bench.replace("  wire using_weight = load_base >= weight_start && load_base < weight_stop;",
                          "  wire using_weight = load_base >= weight_start && load_base < weight_stop;\n"
                          "  wire using_bias = load_base >= bias_start && load_base < bias_end;\n"
                          "  wire using_multiplier = load_base >= multiplier_start && load_base < multiplier_end;")
    anchor = "  always @(posedge clk) begin\n    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin"
    replacement = ("  always @(posedge clk) begin\n"
                   "    if (active && dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.ex_commit && dut.u_core.G_EPV.u_epv.c0_lvb) begin\n"
                   "      if (using_weight) weight_lvb_issues <= weight_lvb_issues + 1;\n"
                   "      if (using_bias) bias_lvb_issues <= bias_lvb_issues + 1;\n"
                   "      if (using_multiplier) multiplier_lvb_issues <= multiplier_lvb_issues + 1;\n"
                   "    end\n"
                   "    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin")
    assert bench.count(anchor) == 1
    bench = bench.replace(anchor, replacement)
    bench = bench.replace('        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end))',
                          '        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||\n'
                          '        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end))')
    old_write = '$write(" weight_words=%0d weight_events=%0d\\n", weight_words, weight_events);'
    new_write = ('$write(" weight_words=%0d weight_events=%0d weight_lvb_issues=%0d bias_lvb_issues=%0d '
                 'multiplier_lvb_issues=%0d\\n", weight_words, weight_events, '
                 'weight_lvb_issues, bias_lvb_issues, multiplier_lvb_issues);')
    assert bench.count(old_write) == 1
    bench = bench.replace(old_write, new_write)
    path = out / "conv2_bias_reuse_bench.v"
    path.write_text(bench, encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-src", type=Path, required=True)
    parser.add_argument("--new-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(IMAGE, out / IMAGE.name)
    rtl = compatibility_rtl(out)
    assert "`define EPV_VRF_WORDS 20" in (rtl / "epv32_defs.vh").read_text(encoding="utf-8")
    bench = make_bench(out)
    simulator = out / "conv2_bias_reuse.vvp"
    subprocess.run(["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                    "-I", str(rtl), "-o", str(simulator), str(bench),
                    *(str(rtl / item) for item in MODULES)], cwd=ROOT, check=True)
    keys = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
            "multipliers", "multipliers_end", "bias", "bias_end")
    answers = []
    for tag, src in (("baseline", args.previous_src), ("candidate", args.new_src)):
        folder = out / tag
        folder.mkdir(exist_ok=True)
        for filename in ("firmware_lo.mem", "firmware_hi.mem"):
            shutil.copyfile(src / filename, folder / filename)
        options = [f"+{key}={value:08x}" for key, value in zip(keys, symbols(src / "firmware.elf"), strict=True)]
        proc = subprocess.run(["vvp", str(simulator), *options], cwd=folder, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=900, check=True)
        (folder / "simulation.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        line = next((line for line in proc.stdout.splitlines() if line.startswith("RESULTS ")), None)
        if line is None:
            raise RuntimeError(proc.stdout[-1000:])
        print(tag, line, flush=True)
        answers.append(line)
    metrics = []
    cycle_keys = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_scores_0",
                  "first_scores_1", "first_scores_2", "decision", "mirror_cycles", "whole_image_cycles",
                  "final_scores_0", "final_scores_1", "final_scores_2", "final_scores_3", "final_scores_4")
    for line in answers:
        row = dict((key, int(value)) for key, value in re.findall(r"(\w+)=(\d+)", line))
        row.update(zip(cycle_keys, map(int, line.split()[1:15]), strict=True))
        metrics.append(row)
    before, after = metrics
    assert before["weight_lvb_issues"] == before["weight_events"] == 576
    assert before["weight_words"] == 2304 and before["bias_lvb_issues"] == 16
    assert after["weight_lvb_issues"] == after["weight_events"] == 576
    assert after["weight_words"] == 2304 and after["bias_lvb_issues"] == 4
    assert before["multiplier_lvb_issues"] == after["multiplier_lvb_issues"] == 4
    raw = [line.split()[1:] for line in answers]
    scores_equal = raw[0][3:7] == raw[1][3:7] and raw[0][9:14] == raw[1][9:14]
    report = {
        "input": str(IMAGE), "input_sha256": sha256(IMAGE),
        "tile_name": "4x4", "bias_reuse": True,
        "rtl": "formal 20-register RTL; Icarus compatibility copy only moves mrun declaration",
        "rtl_defs_sha256": sha256(rtl / "epv32_defs.vh"),
        "rtl_epv_sha256": sha256(rtl / "epv32_epv.v"),
        "bench": "existing ab_bench12.v plus read-only LVB issue counters",
        "baseline": before, "candidate": after,
        "ten_scores_equal": scores_equal,
        "mirror_decision_equal": before["decision"] == after["decision"],
        "conv2_cycle_delta": after["conv2_cycles"] - before["conv2_cycles"],
        "whole_image_cycle_delta": after["whole_image_cycles"] - before["whole_image_cycles"],
        "conv1_cycle_delta": after["conv1_cycles"] - before["conv1_cycles"],
        "pool_fc_cycle_delta": after["pool_fc_cycles"] - before["pool_fc_cycles"],
        "bias_lvb_delta": after["bias_lvb_issues"] - before["bias_lvb_issues"],
        "baseline_firmware_bytes": (args.previous_src / "firmware.bin").stat().st_size,
        "candidate_firmware_bytes": (args.new_src / "firmware.bin").stat().st_size,
        "baseline_firmware_sha256": sha256(args.previous_src / "firmware.bin"),
        "candidate_firmware_sha256": sha256(args.new_src / "firmware.bin"),
        "candidate_firmware_byte_delta": (args.new_src / "firmware.bin").stat().st_size - (args.previous_src / "firmware.bin").stat().st_size,
        "boundary": {
            "image_input_shape": [12, 12, 3], "conv2_input_shape": [10, 10, 16],
            "output_shape": [8, 8, 16], "tiles": 4,
            "sections_y": [[0, 4], [4, 8]], "sections_x": [[0, 4], [4, 8]],
            "registers": {"accumulators": "v0..v15", "weight": "v16",
                          "multiplier": "v17", "bias": "v18", "configured_words": 19},
            "allocator_max_live": 18, "spill_reload_operations": 0,
            "weight_lvb": 576, "weight_words": 2304,
            "baseline_bias_lvb": 16, "candidate_bias_lvb": 4,
        },
    }
    (out / "counts.txt").write_text("\n".join(answers) + "\n", encoding="utf-8")
    (out / "ab_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Ten scores equal: {scores_equal}; mirror decision equal: {report['mirror_decision_equal']}")
    return 0 if scores_equal and report["mirror_decision_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
