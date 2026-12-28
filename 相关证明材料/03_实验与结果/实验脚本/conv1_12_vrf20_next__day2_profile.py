#!/usr/bin/env python3
"""Disjoint cycle/instruction accounting for the formal 12x12 conv1 firmware."""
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
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_conv1_4x4_20261206"))
from run_conv1_4x4_ab import compatibility_rtl, MODULES  # type: ignore

TC = Path("E:/msys64/ucrt64/bin")
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
BASE_BENCH = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/ab_bench12.v"
KEYS = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
        "multipliers", "multipliers_end", "bias", "bias_end", "input_start", "input_end", "prepack_end")


def symbols(elf: Path):
    nm = TC / "riscv64-unknown-elf-nm.exe"
    text = subprocess.check_output([str(nm), "-S", str(elf)], text=True, encoding="utf-8")
    result = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4:
            start = int(parts[0], 16)
            result[parts[3]] = (start, start + int(parts[1], 16))
    conv = [name for name in result if name.startswith("at_cifar10_int8_op_conv1.") and "without" not in name]
    if len(conv) != 1:
        raise RuntimeError(f"Expected one conv1 symbol, got {conv}")
    plain = subprocess.check_output([str(nm), str(elf)], text=True, encoding="utf-8")
    for line in plain.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == "__stack_top":
            start = int(parts[0], 16)
            result[parts[2]] = (start, start)
    names = (conv[0], "at_cifar10_int8_w_conv1", "l1a", "at_cifar10_int8_m_conv1",
             "at_cifar10_int8_b_conv1", "__stack_top")
    return conv[0], {name: result[name] for name in names}


def prepack_end(elf: Path, symbol: str) -> int:
    objdump = TC / "riscv64-unknown-elf-objdump.exe"
    text = subprocess.check_output([str(objdump), "-d", f"--disassemble={symbol}", str(elf)],
                                   text=True, encoding="utf-8", errors="replace")
    for line in text.splitlines():
        match = re.match(r"\s*([0-9a-f]+):.*\.insn\s+4,\s*0x([0-9a-f]+)", line)
        if match and (int(match.group(2), 16) & 0x7000) == 0x4000:
            return int(match.group(1), 16)
    raise RuntimeError("conv1 epv_cfg instruction not found")


def make_bench(out: Path) -> Path:
    text = BASE_BENCH.read_text(encoding="utf-8")
    text = text.replace("  integer weight_words = 0, weight_events = 0;", r'''  integer weight_words = 0, weight_events = 0;
  integer active_cycles = 0, stall_cycles = 0, commit_cycles = 0;
  integer prepack_cycles = 0, weight_cycles = 0, parm_cycles = 0, scalar_cycles = 0;
  integer vmac_cycles = 0, writeback_cycles = 0, other_cycles = 0;
  integer prepack_stalls = 0, weight_stalls = 0, parm_stalls = 0, scalar_stalls = 0;
  integer vmac_stalls = 0, writeback_stalls = 0, other_stalls = 0;
  integer prepack_inst = 0, weight_inst = 0, parm_inst = 0, scalar_inst = 0;
  integer vmac_inst = 0, writeback_inst = 0, other_inst = 0;
  integer weight_issues = 0, bias_issues = 0, multiplier_issues = 0, vmac_issues = 0;
  integer input_lw = 0, packed_lw = 0, output_sw = 0, stack_sw = 0, lvb_issues = 0, svb_issues = 0;
   integer all_scalar_loads = 0, all_scalar_stores = 0;
  reg [31:0] prepack_limit;''')
    text = text.replace("  reg [31:0] bias_start, bias_end;", "  reg [31:0] bias_start, bias_end;\n  reg [31:0] stack_start, stack_limit;") if "bias_start" in text else text
    # ab_bench12 has no bias declaration; add it beside multiplier ranges.
    if "bias_start" not in text:
        text = text.replace("  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;",
                            "  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;\n"
                            "  reg [31:0] bias_start, bias_end;\n"
                            "  reg [31:0] stack_start, stack_limit;")
    text = text.replace("  wire using_weight = load_base >= weight_start && load_base < weight_stop;",
                        "  wire using_weight = load_base >= weight_start && load_base < weight_stop;\n"
                        "  wire using_bias = load_base >= bias_start && load_base < bias_end;\n"
                        "  wire using_multiplier = load_base >= multiplier_start && load_base < multiplier_end;\n"
                        "  wire [31:0] scalar_addr = dut.u_core.mem_addr;\n"
                        "  wire is_scalar_load = dut.u_core.idex_inst[6:0] == 7'h03; wire is_scalar_store = dut.u_core.idex_inst[6:0] == 7'h23; wire scalar_input = is_scalar_load && dut.u_core.idex_f3 == 3'd2 &&\n"
                        "      ((scalar_addr >= act_start && scalar_addr < act_end) ||\n"
                        "       (scalar_addr >= stack_start && scalar_addr < stack_limit));\n"
                        "  wire scalar_output = is_scalar_store && dut.u_core.idex_f3 == 3'd2 &&\n"
                        "       scalar_addr >= act_start && scalar_addr < act_end;\n"
                        "  wire is_lvb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;\n"
                        "  wire is_svb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd1;\n"
                        "  wire is_vmac4s = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd13;\n"
                        "  wire is_requant = dut.u_core.idex_inst[6:0] == 7'h2b &&\n"
                        "       (dut.u_core.idex_inst[31:25] == 7'd4 || dut.u_core.idex_inst[31:25] == 7'd14);\n"
                        "  wire is_relu = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd6;\n"
                        "  wire is_xmv = is_lvb && dut.u_core.idex_inst[14:12] == 3'd3;\n"
                        "  reg [2:0] category;")
    text = text.replace('        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end))',
                        '        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||\n'
                        '        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end) ||\n'
                        '        !$value$plusargs("input_start=%h", stack_start) || !$value$plusargs("input_end=%h", stack_limit) ||\n'
        '        !$value$plusargs("prepack_end=%h", prepack_limit))')
    anchor = "  always @(posedge clk) begin\n    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin"
    replacement = r'''  always @(posedge clk) begin
    if (active) begin
      active_cycles <= active_cycles + 1;
      if (dut.u_core.ex_stall) stall_cycles <= stall_cycles + 1;
      if (dut.u_core.ex_commit) commit_cycles <= commit_cycles + 1;
      if (active_pc < prepack_limit) category = 0;
      else if (is_lvb && using_weight) category = 1;
      else if (is_lvb && (using_bias || using_multiplier)) category = 2;
      else if (scalar_input) category = 3;
      else if (is_vmac4s) category = 4;
      else if (is_requant || is_relu || is_xmv || scalar_output || is_svb) category = 5;
      else category = 6;
      case (category)
        0: begin prepack_cycles <= prepack_cycles + 1; if (dut.u_core.ex_stall) prepack_stalls <= prepack_stalls + 1; if (dut.u_core.ex_commit) prepack_inst <= prepack_inst + 1; end
        1: begin weight_cycles <= weight_cycles + 1; if (dut.u_core.ex_stall) weight_stalls <= weight_stalls + 1; if (dut.u_core.ex_commit) weight_inst <= weight_inst + 1; end
        2: begin parm_cycles <= parm_cycles + 1; if (dut.u_core.ex_stall) parm_stalls <= parm_stalls + 1; if (dut.u_core.ex_commit) parm_inst <= parm_inst + 1; end
        3: begin scalar_cycles <= scalar_cycles + 1; if (dut.u_core.ex_stall) scalar_stalls <= scalar_stalls + 1; if (dut.u_core.ex_commit) scalar_inst <= scalar_inst + 1; end
        4: begin vmac_cycles <= vmac_cycles + 1; if (dut.u_core.ex_stall) vmac_stalls <= vmac_stalls + 1; if (dut.u_core.ex_commit) vmac_inst <= vmac_inst + 1; end
        5: begin writeback_cycles <= writeback_cycles + 1; if (dut.u_core.ex_stall) writeback_stalls <= writeback_stalls + 1; if (dut.u_core.ex_commit) writeback_inst <= writeback_inst + 1; end
        6: begin other_cycles <= other_cycles + 1; if (dut.u_core.ex_stall) other_stalls <= other_stalls + 1; if (dut.u_core.ex_commit) other_inst <= other_inst + 1; end
      endcase
      if (dut.u_core.ex_commit) begin
        if (is_lvb) begin
          lvb_issues <= lvb_issues + 1;
          if (using_weight) weight_issues <= weight_issues + 1;
          if (using_bias) bias_issues <= bias_issues + 1;
          if (using_multiplier) multiplier_issues <= multiplier_issues + 1;
        end
        if (is_svb) svb_issues <= svb_issues + 1;
        if (is_vmac4s) vmac_issues <= vmac_issues + 1;
        if (1'b0) begin
          if (1'b0) input_lw <= input_lw + 1;
          else packed_lw <= packed_lw + 1;
        end
        if (1'b0) output_sw <= output_sw + 1;
         if (1'b0) stack_sw <= stack_sw + 1;
      end
    end
    if (dut.u_core.exmem_valid && dut.u_core.exmem_pc >= entry && dut.u_core.exmem_pc < limit_pc) begin
      if (dut.u_core.exmem_mem_read && dut.u_core.exmem_f3 == 3'd2) begin
        all_scalar_loads <= all_scalar_loads + 1;
        if (dut.u_core.exmem_addr >= act_start && dut.u_core.exmem_addr < act_end) input_lw <= input_lw + 1;
        else if (dut.u_core.exmem_addr >= stack_start && dut.u_core.exmem_addr < stack_limit) packed_lw <= packed_lw + 1;
      end
      if (dut.u_core.exmem_mem_write && dut.u_core.exmem_f3 == 3'd2) begin
        all_scalar_stores <= all_scalar_stores + 1;
        if (dut.u_core.exmem_addr >= act_start && dut.u_core.exmem_addr < act_end) output_sw <= output_sw + 1;
        else if (dut.u_core.exmem_addr >= stack_start && dut.u_core.exmem_addr < stack_limit) stack_sw <= stack_sw + 1;
      end
    end
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin'''
    if text.count(anchor) != 1:
        raise RuntimeError("counter anchor not found exactly once")
    text = text.replace(anchor, replacement)
    old = '$write(" weight_words=%0d weight_events=%0d\\n", weight_words, weight_events);'
    new = ('$write(" weight_words=%0d weight_events=%0d active_cycles=%0d stall_cycles=%0d commit_cycles=%0d\\n", '
           'weight_words, weight_events, active_cycles, stall_cycles, commit_cycles);\n'
           '        $write("CATEGORIES prepack=%0d,%0d,%0d weight=%0d,%0d,%0d parm=%0d,%0d,%0d scalar=%0d,%0d,%0d vmac=%0d,%0d,%0d writeback=%0d,%0d,%0d other=%0d,%0d,%0d\\n", '
           'prepack_inst,prepack_stalls,prepack_cycles, weight_inst,weight_stalls,weight_cycles, '
           'parm_inst,parm_stalls,parm_cycles, scalar_inst,scalar_stalls,scalar_cycles, '
           'vmac_inst,vmac_stalls,vmac_cycles, writeback_inst,writeback_stalls,writeback_cycles, '
           'other_inst,other_stalls,other_cycles);\n'
           '        $write("ISSUES lvb=%0d svb=%0d weight=%0d bias=%0d multiplier=%0d vmac4s=%0d input_lw=%0d packed_lw=%0d output_sw=%0d stack_sw=%0d all_scalar_loads=%0d all_scalar_stores=%0d\\n", '
           'lvb_issues,svb_issues,weight_issues,bias_issues,multiplier_issues,vmac_issues,input_lw,packed_lw,output_sw,stack_sw,all_scalar_loads,all_scalar_stores);')
    if text.count(old) != 1:
        raise RuntimeError("output anchor not found")
    text = text.replace(old, new)
    path = out / "day2_bench12.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(IMAGE, out / IMAGE.name)
    rtl = compatibility_rtl(out)
    if "`define EPV_VRF_WORDS 20" not in (rtl / "epv32_defs.vh").read_text(encoding="utf-8"):
        raise RuntimeError("not the formal 20 VRF RTL")
    bench = make_bench(out)
    simulator = out / "day2_profile.vvp"
    command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
               "-I", str(rtl), "-o", str(simulator), str(bench), *(str(rtl / item) for item in MODULES)]
    compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "compile.log").write_text("$ " + " ".join(command) + "\n" + compiled.stdout + compiled.stderr, encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)
    run = out / "sim"
    run.mkdir(exist_ok=True)
    for name in ("firmware_lo.mem", "firmware_hi.mem"):
        shutil.copyfile(args.src / name, run / name)
    conv, ranges = symbols(args.src / "firmware.elf")
    top = ranges["__stack_top"][0]
    values = (*ranges[conv], *ranges["at_cifar10_int8_w_conv1"], *ranges["l1a"],
              *ranges["at_cifar10_int8_m_conv1"], *ranges["at_cifar10_int8_b_conv1"],
              *(top - 512, top), prepack_end(args.src / "firmware.elf", conv))
    options = [f"+{key}={value:08x}" for key, value in zip(KEYS, values, strict=True)]
    command = ["vvp", str(simulator), *options]
    proc = subprocess.run(command, cwd=run, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    (out / "simulation.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr)
    print(proc.stdout, end="")
    result_line = next(line for line in proc.stdout.splitlines() if line.startswith("RESULTS "))
    cat_line = next(line for line in proc.stdout.splitlines() if line.startswith("CATEGORIES "))
    issue_line = next(line for line in proc.stdout.splitlines() if line.startswith("ISSUES "))
    values = [int(v) for v in result_line.split()[1:15]]
    keys = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_score0", "first_score1", "first_score2",
            "mirror_decision", "mirror_cycles", "whole_image_cycles", "final_score0", "final_score1",
            "final_score2", "final_score3", "final_score4")
    categories = {}
    names = ("rgb_prepack", "weight_lvb", "bias_multiplier_lvb", "scalar_input", "vmac4s", "writeback", "other")
    for name, triple in zip(names, re.findall(r"(\d+),(\d+),(\d+)", cat_line), strict=True):
        inst, stalls, cycles = map(int, triple)
        categories[name] = {"instructions": inst, "stall_cycles": stalls, "cycles": cycles,
                            "issue_cycles": cycles - stalls}
    issues = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", issue_line)}
    totals = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", result_line)}
    report = {
        "method": "Icarus whole formal 20-VRF firmware; each active cycle assigned once to the current EX instruction; stalls separated",
        "input": str(IMAGE), "input_sha256": sha(IMAGE), "conv1_symbol": conv,
        "addresses": ranges, "firmware_bytes": (args.src / "firmware.bin").stat().st_size,
        "firmware_sha256": sha(args.src / "firmware.bin"), "rtl_defs_sha256": sha(rtl / "epv32_defs.vh"),
        "rtl_epv_sha256": sha(rtl / "epv32_epv.v"), "results": dict(zip(keys, values, strict=True)),
        "counters": totals, "categories": categories, "issues": issues,
        "cycle_conservation": sum(v["cycles"] for v in categories.values()) == totals["active_cycles"],
        "instruction_conservation": sum(v["instructions"] for v in categories.values()) == totals["commit_cycles"],
        "stall_conservation": sum(v["stall_cycles"] for v in categories.values()) == totals["stall_cycles"],
        "counter_positions": "conv1_cycles is firmware epv_rd_cycle around the call; active_cycles is idex_valid inside the conv1 ELF range; stall_cycles is ex_stall in that range",
    }
    (out / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("CONSERVATION", report["cycle_conservation"], report["instruction_conservation"], report["stall_conservation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
