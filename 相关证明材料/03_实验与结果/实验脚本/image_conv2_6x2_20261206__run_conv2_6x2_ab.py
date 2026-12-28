#!/usr/bin/env python3
"""Icarus whole-firmware 12x12 A/B for four-rows versus opt-in 6x2 conv2."""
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
sys.path.insert(0, str(ROOT))
from tools.trace_conv2_weights import compatibility_rtl

MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v", "epv32_muldiv.v",
           "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
BASE_BENCH = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/ab_bench12.v"
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"


def symbols(elf: Path):
    nm = shutil.which("riscv64-unknown-elf-nm") or r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-nm.exe"
    output = subprocess.check_output([nm, "-S", str(elf)], text=True)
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-src", type=Path, required=True)
    parser.add_argument("--new-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile", choices=("6x2", "four-cols", "four-rows"), default="6x2")
    parser.add_argument("--reuse-bias", action="store_true")
    args = parser.parse_args()
    if args.reuse_bias and args.tile != "four-rows":
        parser.error("--reuse-bias is isolated to the four-rows candidate")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(IMAGE, out / IMAGE.name)
    rtl = compatibility_rtl(out)
    bench = BASE_BENCH.read_text(encoding="utf-8")
    bench = bench.replace("  integer weight_words = 0, weight_events = 0;",
                          "  integer weight_words = 0, weight_events = 0;\n"
                          "  integer weight_lvb_issues = 0, bias_lvb_issues = 0, multiplier_lvb_issues = 0;\n"
                          "  integer scalar_reads = 0, word_reads = 0;")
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
                   "    if (active && !vector_load && dut.u_core.ex_commit && dut.u_core.idex_mem_read) begin\n"
                   "      scalar_reads <= scalar_reads + 1;\n"
                   "      if (dut.u_core.idex_f3 == 3'd2) word_reads <= word_reads + 1;\n"
                   "    end\n"
                   "    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin")
    assert bench.count(anchor) == 1
    bench = bench.replace(anchor, replacement)
    bench = bench.replace('        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end))',
                          '        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||\n'
                          '        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end))')
    old_write = '$write(" weight_words=%0d weight_events=%0d\\n", weight_words, weight_events);'
    new_write = ('$write(" weight_words=%0d weight_events=%0d weight_lvb_issues=%0d bias_lvb_issues=%0d '
                 'multiplier_lvb_issues=%0d scalar_reads=%0d word_reads=%0d\\n", weight_words, weight_events, '
                 'weight_lvb_issues, bias_lvb_issues, multiplier_lvb_issues, scalar_reads, word_reads);')
    assert bench.count(old_write) == 1
    bench = bench.replace(old_write, new_write)
    bench_path = out / "conv2_6x2_bench.v"
    bench_path.write_text(bench, encoding="utf-8", newline="\n")
    simulator = out / "conv2_6x2.vvp"
    subprocess.run(["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                    "-I", str(rtl), "-o", str(simulator), str(bench_path),
                    *(str(rtl / item) for item in MODULES)], cwd=ROOT, check=True)
    keys = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
            "multipliers", "multipliers_end", "bias", "bias_end")
    answers = []
    for tag, src in (("previous", args.previous_src), ("candidate", args.new_src)):
        folder = out / tag
        folder.mkdir(exist_ok=True)
        for filename in ("firmware_lo.mem", "firmware_hi.mem"):
            shutil.copyfile(src / filename, folder / filename)
        options = [f"+{key}={value:08x}" for key, value in zip(keys, symbols(src / "firmware.elf"), strict=True)]
        proc = subprocess.run(["vvp", str(simulator), *options], cwd=folder, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=900, check=True)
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
    expected_candidate = {"weight_lvb_issues": 1152, "weight_words": 4608,
                          "weight_events": 1152, "bias_lvb_issues": 32} if args.tile == "6x2" else \
                         {"weight_lvb_issues": 864, "weight_words": 3456,
                          "weight_events": 864, "bias_lvb_issues": 4 if args.reuse_bias else 24}
    assert before["weight_lvb_issues"] == 864 and before["weight_words"] == 3456
    assert before["weight_events"] == 864 and before["bias_lvb_issues"] == 24
    for key, value in expected_candidate.items():
        assert after[key] == value, (key, after[key], value)
    assert before["multiplier_lvb_issues"] == after["multiplier_lvb_issues"] == 4
    raw = [line.split()[1:] for line in answers]
    scores_equal = raw[0][3:7] == raw[1][3:7] and raw[0][9:14] == raw[1][9:14]
    assert scores_equal
    report = {
        "input": str(IMAGE), "tile_name": args.tile, "reuse_bias": args.reuse_bias,
        "rtl": "existing widened Icarus compatibility copy; only mrun declaration moved",
        "bench": "existing ab_bench12.v plus read-only counters",
        "previous": before, "candidate": after,
        "scores_and_mirror_equal": scores_equal,
        "conv2_cycle_delta": after["conv2_cycles"] - before["conv2_cycles"] if "conv2_cycles" in before else None,
        "previous_firmware_bytes": (args.previous_src / "firmware.bin").stat().st_size,
        "candidate_firmware_bytes": (args.new_src / "firmware.bin").stat().st_size,
        "previous_firmware_sha256": sha256(args.previous_src / "firmware.bin"),
        "candidate_firmware_sha256": sha256(args.new_src / "firmware.bin"),
        "boundary": {
            "output_shape": [8, 8],
            "four_rows": {"tile_width": 3, "tile_height": 4, "tiles": 6,
                          "sections_y": [[0, 4], [4, 8]], "sections_x": [[0, 3], [3, 6], [6, 8]],
                          "weight_lvb": 864, "weight_words": 3456},
            "candidate": ({"tile_width": 6, "tile_height": 2, "tiles": 8,
                           "sections_y": [[0, 2], [2, 4], [4, 6], [6, 8]],
                           "sections_x": [[0, 6], [6, 8]],
                           "weight_lvb": 1152, "weight_words": 4608} if args.tile == "6x2" else
                          ({"tile_width": 3, "tile_height": 4, "tiles": 6,
                            "sections_y": [[0, 4], [4, 8]],
                            "sections_x": [[0, 3], [3, 6], [6, 8]],
                            "bias_lvb": 4 if args.reuse_bias else 24,
                            "weight_lvb": 864, "weight_words": 3456} if args.tile == "four-rows" else
                          {"tile_width": 4, "tile_height": 3, "tiles": 6,
                           "sections_y": [[0, 3], [3, 6], [6, 8]],
                           "sections_x": [[0, 4], [4, 8], [0, 6], [6, 8]],
                           "tail_strip_width": 6,
                           "weight_lvb": 864, "weight_words": 3456})),
        },
    }
    (out / "counts.txt").write_text("\n".join(answers) + "\n", encoding="utf-8")
    (out / "ab_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Scores and mirror decision equal: {scores_equal}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
