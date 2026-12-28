#!/usr/bin/env python3
"""Icarus conv1 A/B: firmware cycles plus runtime weight/scalar-load counts.

Uses the archived day-8 PYNQ A/B testbench unchanged except for three extra
counters (32-bit scalar reads, byte reads and total non-EPV data reads).  The RTL
is the existing Icarus compatibility copy (only the mrun declaration is moved).
"""
from __future__ import annotations

import argparse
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
BASE_BENCH = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/ab_bench.v"
IMAGE = ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205/image10.mem"


def symbols(elf):
    nm = shutil.which("riscv64-unknown-elf-nm") or r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-nm.exe"
    output = subprocess.check_output([nm, "-S", str(elf)], text=True)
    result = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 4:
            start = int(parts[0], 16)
            result[parts[3]] = (start, start + int(parts[1], 16))
    conv = [name for name in result if name.startswith("at_cifar10_int8_op_conv1.") and "without" not in name]
    assert len(conv) == 1, conv
    return result[conv[0]] + result["at_cifar10_int8_w_conv1"] + result["l1a"] + result["at_cifar10_int8_m_conv1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-src", type=Path, required=True)
    parser.add_argument("--new-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(IMAGE, out / IMAGE.name)
    rtl = compatibility_rtl(out)
    bench = BASE_BENCH.read_text(encoding="utf-8")
    bench = bench.replace("  integer weight_words = 0, weight_events = 0;",
                          "  integer weight_words = 0, weight_events = 0;\n"
                          "  integer scalar_reads = 0, word_reads = 0, byte_reads = 0;\n"
                          "  integer weight_lvb_issues = 0;")
    anchor = "  always @(posedge clk) begin\n    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin"
    replacement = ("  always @(posedge clk) begin\n"
                   "    if (active && dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.ex_commit &&\n"
                   "        dut.u_core.G_EPV.u_epv.c0_lvb && using_weight)\n"
                   "      weight_lvb_issues <= weight_lvb_issues + 1;\n"
                   "    if (active && !vector_load && dut.u_core.ex_commit && dut.u_core.idex_mem_read) begin\n"
                   "      scalar_reads <= scalar_reads + 1;\n"
                   "      if (dut.u_core.idex_f3 == 3'd2) word_reads <= word_reads + 1;\n"
                   "      if (dut.u_core.idex_f3 == 3'd4) byte_reads <= byte_reads + 1;\n"
                   "    end\n"
                   "    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin")
    assert bench.count(anchor) == 1
    bench = bench.replace(anchor, replacement)
    bench = bench.replace('$write(" weight_words=%0d weight_events=%0d\\n", weight_words, weight_events);',
                          '$write(" weight_words=%0d weight_events=%0d scalar_reads=%0d word_reads=%0d byte_reads=%0d weight_lvb_issues=%0d\\n", weight_words, weight_events, scalar_reads, word_reads, byte_reads, weight_lvb_issues);')
    bench_path = out / "conv1_bench.v"
    bench_path.write_text(bench, encoding="utf-8")
    simulator = out / "conv1.vvp"
    subprocess.run(["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                    "-I", str(rtl), "-o", str(simulator), str(bench_path),
                    *(str(rtl / item) for item in MODULES)], cwd=ROOT, check=True)
    keys = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
            "multipliers", "multipliers_end")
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
    for line in answers:
        row = dict((key, int(value)) for key, value in re.findall(r"(\w+)=(\d+)", line))
        metrics.append(row)
    before, after = metrics
    assert before["weight_lvb_issues"] == 576 and after["weight_lvb_issues"] == 216
    assert before["weight_words"] == 2304 and after["weight_words"] == 864
    assert before["weight_events"] == 576 and after["weight_events"] == 216
    assert before["byte_reads"] == after["byte_reads"] == 300
    (out / "conv1_counts.txt").write_text("\n".join(answers) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
