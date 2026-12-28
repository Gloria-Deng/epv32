#!/usr/bin/env python3
"""Profile the formal 12x12 conv2 with one exclusive owner per active cycle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/ab/ab_bench12.v"
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
TC = Path("E:/msys64/ucrt64/bin")
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_conv1_4x4_20261206"))
from run_conv1_4x4_ab import compatibility_rtl, MODULES  # noqa: E402

KEYS = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
        "multipliers", "multipliers_end", "bias", "bias_end", "output", "output_end",
        "stack_start", "stack_end")
NAMES = ("weight_lvb", "bias_multiplier_lvb", "scalar_input_l1a", "vmac4s",
         "requant_relu_writeback", "other")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(elf: Path):
    nm = str(TC / "riscv64-unknown-elf-nm.exe")
    sized = subprocess.check_output([nm, "-S", str(elf)], text=True, encoding="utf-8")
    table = {}
    for line in sized.splitlines():
        fields = line.split()
        if len(fields) == 4:
            start = int(fields[0], 16)
            table[fields[3]] = (start, start + int(fields[1], 16))
    conv = [name for name in table if name.startswith("at_cifar10_int8_op_conv2.") and "without" not in name]
    if len(conv) != 1:
        raise RuntimeError(f"Expected one conv2 symbol, got {conv}")
    plain = subprocess.check_output([nm, str(elf)], text=True, encoding="utf-8")
    for line in plain.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == "__stack_top":
            top = int(fields[0], 16)
            table[fields[2]] = (top, top)
    required = (conv[0], "at_cifar10_int8_w_conv2", "l1a", "l2a", "at_cifar10_int8_m_conv2",
                "at_cifar10_int8_b_conv2", "__stack_top")
    return conv[0], {name: table[name] for name in required}


def stack_frame(elf: Path, symbol: str) -> tuple[int, str]:
    """Read the fixed conv2 stack allocation from its first addi sp,sp,-N."""
    objdump = str(TC / "riscv64-unknown-elf-objdump.exe")
    text = subprocess.check_output([objdump, "-d", f"--disassemble={symbol}", str(elf)],
                                   text=True, encoding="utf-8", errors="replace")
    match = re.search(r"addi\s+sp,sp,-(\d+)", text)
    if not match:
        raise RuntimeError("conv2 fixed stack allocation not found")
    return int(match.group(1)), match.group(0)


def make_bench(out: Path) -> Path:
    text = BENCH.read_text(encoding="utf-8")
    original_active = ("  wire [31:0] active_pc = dut.u_core.idex_pc;\n"
                       "  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;\n"
                       "  wire vector_load = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;\n")
    if text.count(original_active) != 1:
        raise RuntimeError("original active declarations missing")
    text = text.replace(original_active, "")
    old = "  integer weight_words = 0, weight_events = 0;"
    new = r'''  integer weight_words = 0, weight_events = 0;
  integer active_cycles = 0, stall_cycles = 0, commit_cycles = 0;
  integer cat_cycles[0:5], cat_stalls[0:5], cat_inst[0:5];
  integer weight_issues = 0, bias_issues = 0, multiplier_issues = 0, vmac_issues = 0;
  integer bias_words = 0, multiplier_words = 0;
  integer input_lw = 0, stack_lw = 0, output_sw = 0, stack_sw = 0;
  integer other_loads = 0, other_stores = 0, all_loads = 0, all_stores = 0;
  integer active_index = 0, clock_cycle = 0, cat, fd, frame_bytes;
  reg last_active = 0;
  reg [1023:0] event_path;
  reg [31:0] stack_start, stack_end, bias_start, bias_end, output_start, output_end;
  reg [31:0] scalar_addr;
  wire [31:0] active_pc = dut.u_core.idex_pc;
  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;
  wire vector_load = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;
  wire using_bias = class_base >= bias_start && class_base < bias_end;
  wire using_multiplier = class_base >= multiplier_start && class_base < multiplier_end;
  wire is_scalar_load = dut.u_core.idex_inst[6:0] == 7'h03;
  wire is_scalar_store = dut.u_core.idex_inst[6:0] == 7'h23;
  wire scalar_input = is_scalar_load && scalar_addr >= act_start && scalar_addr < act_end;
  wire scalar_output = is_scalar_store && scalar_addr >= output_start && scalar_addr < output_end;
  wire is_lvb = vector_load;
  wire is_svb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd1;
  wire is_vmac4s = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd13;
  wire is_requant = dut.u_core.idex_inst[6:0] == 7'h2b &&
      (dut.u_core.idex_inst[31:25] == 7'd4 || dut.u_core.idex_inst[31:25] == 7'd14);
  wire is_relu = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd6;
  wire is_xmv = is_lvb && dut.u_core.idex_inst[14:12] == 3'd3;
  initial begin
    for (cat = 0; cat < 6; cat = cat + 1) begin cat_cycles[cat] = 0; cat_stalls[cat] = 0; cat_inst[cat] = 0; end
  end'''
    if text.count(old) != 1:
        raise RuntimeError("counter declaration anchor missing")
    text = text.replace(old, new)
    old = "  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;\n  wire using_weight = load_base >= weight_start && load_base < weight_stop;"
    new = ("  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;\n"
           "  wire [31:0] class_base = (dut.u_core.G_EPV.u_epv.mrun || dut.u_core.G_EPV.u_epv.base_valid) ? load_base : dut.u_core.G_EPV.u_epv.i_gpr1;\n"
           "  wire using_weight = class_base >= weight_start && class_base < weight_stop;\n"
           "  assign scalar_addr = dut.u_core.mem_addr;")
    text = text.replace(old, new)
    old = '        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end))'
    new = ('        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||\n'
           '        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end) ||\n'
           '        !$value$plusargs("output=%h", output_start) || !$value$plusargs("output_end=%h", output_end) ||\n'
           '        !$value$plusargs("stack_start=%h", stack_start) || !$value$plusargs("stack_end=%h", stack_end) ||\n'
           '        !$value$plusargs("frame_bytes=%d", frame_bytes) || !$value$plusargs("event_csv=%s", event_path))')
    if text.count(old) != 1:
        raise RuntimeError("plusargs anchor missing")
    text = text.replace(old, new)
    text = text.replace('    $readmemh("../image12.mem", image);',
                        '    fd = $fopen(event_path, "w");\n'
                        '    if (fd == 0) $fatal(1, "cannot open event CSV");\n'
                        '    $fdisplay(fd, "active_index,clock_cycle,pc,instruction,category,stall,commit,scalar_addr,lvb_base");\n'
                        '    $readmemh("../image12.mem", image);')
    anchor = "  always @(posedge clk) begin\n    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin"
    replacement = r'''  always @(posedge clk) begin
    clock_cycle <= clock_cycle + 1;
    if (active) begin
      if (!last_active) active_index <= 0;
      else active_index <= active_index + 1;
      last_active <= 1;
      active_cycles <= active_cycles + 1;
      if (dut.u_core.ex_stall) stall_cycles <= stall_cycles + 1;
      if (dut.u_core.ex_commit) commit_cycles <= commit_cycles + 1;
      if (is_lvb && using_weight) cat = 0;
      else if (is_lvb && (using_bias || using_multiplier)) cat = 1;
      else if (scalar_input) cat = 2;
      else if (is_vmac4s) cat = 3;
      else if (is_requant || is_relu || is_xmv || scalar_output || is_svb) cat = 4;
      else cat = 5;
      cat_cycles[cat] <= cat_cycles[cat] + 1;
      if (dut.u_core.ex_stall) cat_stalls[cat] <= cat_stalls[cat] + 1;
      if (dut.u_core.ex_commit) cat_inst[cat] <= cat_inst[cat] + 1;
      $fdisplay(fd, "%0d,%0d,%08x,%08x,%0d,%0d,%0d,%08x,%08x", active_index, clock_cycle,
                active_pc, dut.u_core.idex_inst, cat, dut.u_core.ex_stall, dut.u_core.ex_commit,
                scalar_addr, class_base);
      if (dut.u_core.ex_commit) begin
        if (is_lvb) begin
          if (using_weight) weight_issues <= weight_issues + 1;
          if (using_bias) bias_issues <= bias_issues + 1;
          if (using_multiplier) multiplier_issues <= multiplier_issues + 1;
        end
        if (is_vmac4s) vmac_issues <= vmac_issues + 1;
        if (is_scalar_load) begin
          all_loads <= all_loads + 1;
          if (scalar_input) input_lw <= input_lw + 1;
          else if (scalar_addr >= stack_start && scalar_addr < stack_end) stack_lw <= stack_lw + 1;
          else other_loads <= other_loads + 1;
        end
        if (is_scalar_store) begin
          all_stores <= all_stores + 1;
          if (scalar_output) output_sw <= output_sw + 1;
          else if (scalar_addr >= stack_start && scalar_addr < stack_end) stack_sw <= stack_sw + 1;
          else other_stores <= other_stores + 1;
        end
      end
    end else last_active <= 0;
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load) begin
      if (using_weight) weight_words <= weight_words + 1;
      if (using_bias) bias_words <= bias_words + 1;
      if (using_multiplier) multiplier_words <= multiplier_words + 1;
    end
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin'''
    if text.count(anchor) != 1:
        raise RuntimeError("counter block anchor missing")
    text = text.replace(anchor, replacement)
    old = '$write(" weight_words=%0d weight_events=%0d\\n", weight_words, weight_events);'
    new = ('$write(" weight_words=%0d weight_events=%0d active_cycles=%0d stall_cycles=%0d commit_cycles=%0d\\n", '
           'weight_words, weight_events, active_cycles, stall_cycles, commit_cycles);\n'
           '        $write("CATEGORIES"); for (cat = 0; cat < 6; cat = cat + 1) '
           '$write(" %0d,%0d,%0d", cat_inst[cat],cat_stalls[cat],cat_cycles[cat]); $write("\\n");\n'
           '        $write("ISSUES weight=%0d bias=%0d multiplier=%0d weight_words=%0d bias_words=%0d multiplier_words=%0d vmac4s=%0d input_lw=%0d stack_lw=%0d output_sw=%0d stack_sw=%0d other_loads=%0d other_stores=%0d all_loads=%0d all_stores=%0d\\n", '
           'weight_issues,bias_issues,multiplier_issues,weight_words,bias_words,multiplier_words,vmac_issues,'
           'input_lw,stack_lw,output_sw,stack_sw,other_loads,other_stores,all_loads,all_stores);\n'
           '        $write("STACK %0d %0d %0d\\n", stack_start,stack_end,frame_bytes);\n'
           '        $fclose(fd);')
    if text.count(old) != 1:
        raise RuntimeError("output anchor missing")
    text = text.replace(old, new)
    path = out / "conv2_profile_bench.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def event_tables(out: Path, ranges):
    rows = list(csv.DictReader((out / "sim/active_cycles.csv").open(encoding="utf-8")))
    groups = []
    cycle_groups = []
    for row in rows:
        key = (row["pc"], row["instruction"])
        if not groups or groups[-1]["key"] != key or groups[-1]["rows"][-1]["active_index"] != str(int(row["active_index"]) - 1):
            groups.append({"key": key, "rows": []})
        groups[-1]["rows"].append(row)
        cycle_key = key + (row["category"],)
        if not cycle_groups or cycle_groups[-1]["key"] != cycle_key or cycle_groups[-1]["rows"][-1]["active_index"] != str(int(row["active_index"]) - 1):
            cycle_groups.append({"key": cycle_key, "rows": []})
        cycle_groups[-1]["rows"].append(row)
    for name, select in (
        ("weight_lvb_events.csv", lambda g: any(r["category"] == "0" and r["commit"] == "1" for r in g["rows"])),
        ("input_l1a_read_events.csv", lambda g: any(r["category"] == "2" and r["commit"] == "1" for r in g["rows"])),
    ):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("event", "start_active_index", "end_active_index", "pc", "instruction", "address", "cycles", "stall_cycles", "commits"))
            event = 0
            for group in groups:
                if not select(group):
                    continue
                event += 1
                first, last = group["rows"][0], group["rows"][-1]
                address = last["lvb_base"] if name.startswith("weight") else first["scalar_addr"]
                writer.writerow((event, first["active_index"], last["active_index"], first["pc"], first["instruction"],
                                 address, len(group["rows"]), sum(int(r["stall"]) for r in group["rows"]),
                                 sum(int(r["commit"]) for r in group["rows"])))
    instruction_counts = {}
    for group in cycle_groups:
        name = NAMES[int(group["rows"][0]["category"])]
        item = instruction_counts.setdefault(name, {"instructions": 0, "stall_cycles": 0, "cycles": 0})
        item["instructions"] += sum(int(r["commit"]) for r in group["rows"])
        item["stall_cycles"] += sum(int(r["stall"]) for r in group["rows"])
        item["cycles"] += len(group["rows"])
        item["issue_cycles"] = item["cycles"] - item["stall_cycles"]
    committed_intervals = sum(any(int(r["commit"]) for r in group["rows"]) for group in groups)
    return instruction_counts, len(rows), committed_intervals


def main():
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out != Path(__file__).resolve().parent:
        raise RuntimeError("--out must be this script's directory")
    out.mkdir(parents=True, exist_ok=True)
    src = args.src.resolve()
    shutil.copyfile(IMAGE, out / IMAGE.name)
    rtl = compatibility_rtl(out)
    if "`define EPV_VRF_WORDS 20" not in (rtl / "epv32_defs.vh").read_text(encoding="utf-8"):
        raise RuntimeError("not formal 20 VRF RTL")
    bench = make_bench(out)
    simulator = out / "conv2_profile.vvp"
    command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
               "-I", str(rtl), "-o", str(simulator), str(bench), *(str(rtl / item) for item in MODULES)]
    compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "compile.log").write_text("$ " + " ".join(command) + "\n" + compiled.stdout + compiled.stderr, encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)
    run = out / "sim"
    run.mkdir(exist_ok=True)
    for name in ("firmware_lo.mem", "firmware_hi.mem"):
        shutil.copyfile(src / name, run / name)
    conv, ranges = symbols(src / "firmware.elf")
    top = ranges["__stack_top"][0]
    frame_bytes, frame_instruction = stack_frame(src / "firmware.elf", conv)
    values = (*ranges[conv], *ranges["at_cifar10_int8_w_conv2"], *ranges["l1a"],
              *ranges["at_cifar10_int8_m_conv2"], *ranges["at_cifar10_int8_b_conv2"], *ranges["l2a"],
              top - 2048, top)
    options = [f"+{key}={value:08x}" for key, value in zip(KEYS, values, strict=True)]
    options.extend((f"+frame_bytes={frame_bytes}", "+event_csv=active_cycles.csv"))
    command = ["vvp", str(simulator), *options]
    proc = subprocess.run(command, cwd=run, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    (out / "simulation.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr)
    print(proc.stdout, end="")
    result_line = next(line for line in proc.stdout.splitlines() if line.startswith("RESULTS "))
    cat_line = next(line for line in proc.stdout.splitlines() if line.startswith("CATEGORIES"))
    issue_line = next(line for line in proc.stdout.splitlines() if line.startswith("ISSUES "))
    stack_line = next(line for line in proc.stdout.splitlines() if line.startswith("STACK "))
    stack_observed = [int(value) for value in stack_line.split()[1:]]
    categories = {}
    for name, triple in zip(NAMES, re.findall(r"(\d+),(\d+),(\d+)", cat_line), strict=True):
        inst, stalls, cycles = map(int, triple)
        categories[name] = {"instructions": inst, "stall_cycles": stalls, "cycles": cycles,
                            "issue_cycles": cycles - stalls}
    totals = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", result_line)}
    issues = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", issue_line)}
    raw = [int(value) for value in result_line.split()[1:15]]
    result_keys = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_score0", "first_score1", "first_score2",
                   "mirror_decision", "mirror_cycles", "whole_image_cycles", "final_score0", "final_score1",
                   "final_score2", "final_score3", "final_score4")
    from_cycles, cycle_rows, instruction_rows = event_tables(out, ranges)
    weight_events = list(csv.DictReader((out / "weight_lvb_events.csv").open(encoding="utf-8")))
    input_events = list(csv.DictReader((out / "input_l1a_read_events.csv").open(encoding="utf-8")))
    checks = {
        "cycle_conservation": sum(v["cycles"] for v in categories.values()) == totals["active_cycles"],
        "instruction_conservation": sum(v["instructions"] for v in categories.values()) == totals["commit_cycles"],
        "stall_conservation": sum(v["stall_cycles"] for v in categories.values()) == totals["stall_cycles"],
        "active_plus_stall_equals_cycles": totals["active_cycles"] + totals["stall_cycles"] == totals["active_cycles"],
        "cycle_csv_rows": cycle_rows == totals["active_cycles"],
        "csv_reclassification_matches": from_cycles == categories,
        "scalar_load_conservation": issues["input_lw"] + issues["stack_lw"] + issues["other_loads"] == issues["all_loads"],
        "scalar_store_conservation": issues["output_sw"] + issues["stack_sw"] + issues["other_stores"] == issues["all_stores"],
        "weight_lvb_words": issues["weight_words"] == 4 * issues["weight"],
        "bias_lvb_words": issues["bias_words"] == 4 * issues["bias"],
        "multiplier_lvb_words": issues["multiplier_words"] == 4 * issues["multiplier"],
        "weight_event_csv_count": len(weight_events) == issues["weight"],
        "input_event_csv_count": len(input_events) == issues["input_lw"],
        "weight_event_csv_addresses": all(ranges["at_cifar10_int8_w_conv2"][0] <= int(row["address"], 16) < ranges["at_cifar10_int8_w_conv2"][1] for row in weight_events),
        "input_event_csv_addresses": all(ranges["l1a"][0] <= int(row["address"], 16) < ranges["l1a"][1] for row in input_events),
        "weight_event_csv_cycles": sum(int(row["cycles"]) for row in weight_events) == categories["weight_lvb"]["cycles"],
        "weight_event_csv_stalls": sum(int(row["stall_cycles"]) for row in weight_events) == categories["weight_lvb"]["stall_cycles"],
        "input_event_csv_cycles": sum(int(row["cycles"]) for row in input_events) == categories["scalar_input_l1a"]["cycles"],
        "input_event_csv_stalls": sum(int(row["stall_cycles"]) for row in input_events) == categories["scalar_input_l1a"]["stall_cycles"],
    }
    # active_cycles already includes stalls; the identity is active = issue + stall.
    checks.pop("active_plus_stall_equals_cycles")
    checks["active_equals_issue_plus_stall"] = totals["active_cycles"] == totals["commit_cycles"] + totals["stall_cycles"]
    report = {
        "method": "Icarus whole formal 20-VRF 5x3 firmware; active=idex_valid in conv2 ELF range; every active cycle assigned once by current EX instruction; stalls use ex_stall; LVB classification uses the RTL effective base (i_gpr1 before base_q is valid)",
        "source": str(src), "input": str(IMAGE), "input_sha256": sha(IMAGE),
        "firmware_bytes": (src / "firmware.bin").stat().st_size, "firmware_sha256": sha(src / "firmware.bin"),
        "rtl_defs_sha256": sha(rtl / "epv32_defs.vh"), "rtl_epv_sha256": sha(rtl / "epv32_epv.v"),
        "rtl_note": "simulation copy only moves reg mrun above first use for Icarus; formal RTL otherwise unchanged",
        "conv2_symbol": conv, "addresses": ranges, "stack_frame": {"start": stack_observed[0], "end": stack_observed[1],
            "bytes": stack_observed[2], "linker_stack_top": top, "allocation_instruction": frame_instruction,
            "note": "conservative 2048-byte window below current linker stack top; conv2 allocates 96 bytes locally; control data, not packed input"},
        "results": dict(zip(result_keys, raw, strict=True)), "counters": totals,
        "categories": categories, "issues": issues, "checks": checks,
        "csv_instruction_intervals": instruction_rows,
        "counter_positions": "conv2_cycles is firmware epv_rd_cycle difference; active_cycles is idex_valid in conv2 ELF range; stalls are ex_stall; ex_commit is retired instruction count",
        "board_reference": {"conv2_cycles": 19227, "source": "03_实验与结果/results/bench/conv1_12_vrf20_next/README.md line 11",
                            "status": "historical PYNQ-Z2 measurement, not measured in this run"},
    }
    (out / "profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CHECKS", json.dumps(checks, ensure_ascii=False))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
