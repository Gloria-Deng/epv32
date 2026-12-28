#!/usr/bin/env python3
"""Whole-firmware Icarus A/B for formal 12x12 conv1 2x3 versus built 5x2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import day2_profile as base  # noqa: E402

DAY4_KEYS = base.KEYS[:-1] + ("frame_start", "frame_end", "prepack_end")


def sha(path: Path) -> str:
    return base.sha(path)


def parse_profile(stdout: str):
    result_line = next(line for line in stdout.splitlines() if line.startswith("RESULTS "))
    cat_line = next(line for line in stdout.splitlines() if line.startswith("CATEGORIES "))
    issue_line = next(line for line in stdout.splitlines() if line.startswith("ISSUES "))
    raw = [int(value) for value in result_line.split()[1:15]]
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
    final_words = raw[9:14]
    final_scores = []
    for word in final_words:
        for value in (word & 0xffff, word >> 16):
            final_scores.append(value - 65536 if value >= 32768 else value)
    return {
        "results": dict(zip(keys, raw, strict=True)),
        "raw_results": raw,
        "final_score_words": final_words,
        "final_scores": final_scores,
        "counters": totals,
        "categories": categories,
        "issues": issues,
        "cycle_conservation": sum(v["cycles"] for v in categories.values()) == totals["active_cycles"],
        "instruction_conservation": sum(v["instructions"] for v in categories.values()) == totals["commit_cycles"],
        "stall_conservation": sum(v["stall_cycles"] for v in categories.values()) == totals["stall_cycles"],
        "scalar_load_conservation": categories["scalar_input"]["instructions"] == issues["all_scalar_loads"],
        "scalar_load_address_conservation": issues["input_lw"] + issues["packed_lw"] == issues["all_scalar_loads"],
        "scalar_store_address_conservation": issues["output_sw"] + issues["stack_sw"] == issues["all_scalar_stores"],
    }


def make_day4_bench(out: Path) -> Path:
    """Add EX-committed scalar address counters to the existing 12x12 bench."""
    generated = base.make_bench(out)
    text = generated.read_text(encoding="utf-8")
    old = "  reg [31:0] stack_start, stack_limit;"
    new = "  reg [31:0] stack_start, stack_limit;\n  reg [31:0] frame_start, frame_end;"
    assert text.count(old) == 1
    text = text.replace(old, new)
    old = ("wire scalar_input = is_scalar_load && dut.u_core.idex_f3 == 3'd2 &&\n"
           "      ((scalar_addr >= act_start && scalar_addr < act_end) ||\n"
           "       (scalar_addr >= stack_start && scalar_addr < stack_limit));")
    new = ("wire scalar_input = is_scalar_load &&\n"
           "      ((scalar_addr >= stack_start && scalar_addr < stack_limit) ||\n"
           "       (scalar_addr >= frame_start && scalar_addr < frame_end));")
    assert text.count(old) == 1
    text = text.replace(old, new)
    old = '        !$value$plusargs("prepack_end=%h", prepack_limit))'
    new = ('        !$value$plusargs("frame_start=%h", frame_start) || !$value$plusargs("frame_end=%h", frame_end) ||\n'
           '        !$value$plusargs("prepack_end=%h", prepack_limit))')
    assert text.count(old) == 1
    text = text.replace(old, new)
    old = """    if (dut.u_core.exmem_valid && dut.u_core.exmem_pc >= entry && dut.u_core.exmem_pc < limit_pc) begin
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
"""
    new = """    if (active && dut.u_core.ex_commit) begin
      if (dut.u_core.idex_mem_read) begin
        all_scalar_loads <= all_scalar_loads + 1;
        if (scalar_addr >= stack_start && scalar_addr < stack_limit) input_lw <= input_lw + 1;
        else if (scalar_addr >= frame_start && scalar_addr < frame_end) packed_lw <= packed_lw + 1;
      end
      if (dut.u_core.idex_mem_write) begin
        all_scalar_stores <= all_scalar_stores + 1;
        if (scalar_addr >= act_start && scalar_addr < act_end) output_sw <= output_sw + 1;
        else if (scalar_addr >= frame_start && scalar_addr < frame_end) stack_sw <= stack_sw + 1;
      end
    end
"""
    assert text.count(old) == 1
    text = text.replace(old, new)
    old = ("      if (active_pc < prepack_limit) category = 0;\n"
           "      else if (is_lvb && using_weight) category = 1;\n"
           "      else if (is_lvb && (using_bias || using_multiplier)) category = 2;\n"
           "      else if (scalar_input) category = 3;")
    new = ("      if (scalar_input) category = 3;\n"
           "      else if (active_pc < prepack_limit) category = 0;\n"
           "      else if (is_lvb && using_weight) category = 1;\n"
           "      else if (is_lvb && (using_bias || using_multiplier)) category = 2;")
    assert text.count(old) == 1
    text = text.replace(old, new)
    text = text.replace("   integer all_scalar_loads = 0, all_scalar_stores = 0;",
                        "   integer all_scalar_loads = 0, all_scalar_stores = 0, other_loads = 0;")
    text = text.replace("        else if (scalar_addr >= frame_start && scalar_addr < frame_end) packed_lw <= packed_lw + 1;",
                        "        else if (scalar_addr >= frame_start && scalar_addr < frame_end) packed_lw <= packed_lw + 1;\n"
                        "        else other_loads <= other_loads + 1;")
    text = text.replace('all_scalar_loads=%0d all_scalar_stores=%0d\\n", lvb_issues,svb_issues,weight_issues,bias_issues,multiplier_issues,vmac_issues,input_lw,packed_lw,output_sw,stack_sw,all_scalar_loads,all_scalar_stores);',
                        'all_scalar_loads=%0d all_scalar_stores=%0d other_loads=%0d\\n", lvb_issues,svb_issues,weight_issues,bias_issues,multiplier_issues,vmac_issues,input_lw,packed_lw,output_sw,stack_sw,all_scalar_loads,all_scalar_stores,other_loads);')
    path = out / "day4_bench12.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def resident_memory(work: Path):
    text = (work / "shared/resident.map").read_text(encoding="utf-8", errors="replace")
    bss = re.search(r"(0x[0-9a-fA-F]+)\s+__bss_end = \.", text)
    top = re.search(r"(0x[0-9a-fA-F]+)\s+__stack_top = ", text)
    if not bss or not top:
        raise RuntimeError("resident stack symbols not found")
    stack = int(top.group(1), 16) - int(bss.group(1), 16)
    return {
        "ram_bytes": 48 * 1024,
        "firmware_image_bytes": (work / "shared/resident.bin").stat().st_size,
        "firmware_image_sha256": sha(work / "shared/resident.bin"),
        "static_memory_bytes": 48 * 1024 - 512 - stack,
        "host_input_bytes": 512,
        "available_stack_bytes": stack,
        "bss_end": int(bss.group(1), 16),
        "stack_top": int(top.group(1), 16),
    }


def run_tag(tag: str, work: Path, out: Path, simulator: Path, keys):
    folder = out / tag
    folder.mkdir(exist_ok=True)
    for filename in ("firmware_lo.mem", "firmware_hi.mem"):
        shutil.copyfile(work / "image10/src" / filename, folder / filename)
    conv, ranges = base.symbols(work / "image10/src/firmware.elf")
    top = ranges["__stack_top"][0]
    values = (*ranges[conv], *ranges["at_cifar10_int8_w_conv1"], *ranges["l1a"],
              *ranges["at_cifar10_int8_m_conv1"], *ranges["at_cifar10_int8_b_conv1"],
              top, top + 512, top - 2048, top,
              base.prepack_end(work / "image10/src/firmware.elf", conv))
    options = [f"+{key}={value:08x}" for key, value in zip(keys, values, strict=True)]
    command = ["vvp", str(simulator), *options]
    proc = subprocess.run(command, cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=900)
    (folder / "simulation.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr)
    profile = parse_profile(proc.stdout)
    profile.update({
        "tag": tag,
        "source": str(work),
        "conv1_symbol": conv,
        "addresses": ranges,
        "image_firmware_bytes": (work / "image10/src/firmware.bin").stat().st_size,
        "image_firmware_sha256": sha(work / "image10/src/firmware.bin"),
        "resident": resident_memory(work),
        "method": "same ab_bench12.v, image12.mem, simulator and formal 20-VRF RTL for both tags",
    })
    (folder / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(tag, next(line for line in proc.stdout.splitlines() if line.startswith("RESULTS ")), flush=True)
    print(tag, next(line for line in proc.stdout.splitlines() if line.startswith("CATEGORIES ")), flush=True)
    print(tag, next(line for line in proc.stdout.splitlines() if line.startswith("ISSUES ")), flush=True)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base.IMAGE, out / base.IMAGE.name)
    rtl = base.compatibility_rtl(out)
    if "`define EPV_VRF_WORDS 20" not in (rtl / "epv32_defs.vh").read_text(encoding="utf-8"):
        raise RuntimeError("not the formal 20 VRF RTL")
    bench = make_day4_bench(out)
    simulator = out / "day4_profile.vvp"
    command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
               "-I", str(rtl), "-o", str(simulator), str(bench), *(str(rtl / item) for item in base.MODULES)]
    compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    (out / "compile.log").write_text("$ " + " ".join(command) + "\n" + compiled.stdout + compiled.stderr, encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)
    formal = run_tag("original12", args.formal.resolve(), out, simulator, DAY4_KEYS)
    candidate = run_tag("day4_5x2", args.candidate.resolve(), out, simulator, DAY4_KEYS)
    scores_equal = formal["final_score_words"] == candidate["final_score_words"]
    first_words_equal = formal["raw_results"][3:6] == candidate["raw_results"][3:6]
    mirror_equal = formal["results"]["mirror_decision"] == candidate["results"]["mirror_decision"]
    report = {
        "method": "Icarus whole formal 20-VRF firmware; one compiled bench and simulator, same image12.mem",
        "input": str(base.IMAGE), "input_sha256": sha(base.IMAGE),
        "bench": str(bench), "bench_sha256": sha(bench),
        "rtl_defs_sha256": sha(rtl / "epv32_defs.vh"),
        "rtl_epv_sha256": sha(rtl / "epv32_epv.v"),
        "rtl_note": "formal RTL; simulation copy only moves the mrun declaration for Icarus",
        "formal": formal, "candidate": candidate,
        "all_ten_final_scores_equal": scores_equal,
        "first_pass_packed_scores_equal": first_words_equal,
        "mirror_decision_equal": mirror_equal,
        "deltas_candidate_minus_formal": {
            "conv1_cycles": candidate["results"]["conv1_cycles"] - formal["results"]["conv1_cycles"],
            "conv2_cycles": candidate["results"]["conv2_cycles"] - formal["results"]["conv2_cycles"],
            "whole_image_cycles": candidate["results"]["whole_image_cycles"] - formal["results"]["whole_image_cycles"],
            "weight_lvb_issues": candidate["issues"]["weight"] - formal["issues"]["weight"],
            "scalar_input_loads": candidate["issues"]["all_scalar_loads"] - formal["issues"]["all_scalar_loads"],
            "host_input_byte_loads": candidate["issues"]["input_lw"] - formal["issues"]["input_lw"],
            "packed_rgb_stack_loads": candidate["issues"]["packed_lw"] - formal["issues"]["packed_lw"],
            "scalar_output_stores": candidate["issues"]["output_sw"] - formal["issues"]["output_sw"],
            "stack_stores": candidate["issues"]["stack_sw"] - formal["issues"]["stack_sw"],
            "image_firmware_bytes": candidate["image_firmware_bytes"] - formal["image_firmware_bytes"],
            "resident_firmware_bytes": candidate["resident"]["firmware_image_bytes"] - formal["resident"]["firmware_image_bytes"],
            "available_stack_bytes": candidate["resident"]["available_stack_bytes"] - formal["resident"]["available_stack_bytes"],
        },
        "counter_positions": "conv1/conv2/whole cycles are firmware epv_rd_cycle differences; category cycles are idex_valid inside the conv1 ELF range; stalls are ex_stall in that range",
    }
    (out / "day4_ab_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = []
    for tag in ("original12", "day4_5x2"):
        profile = formal if tag == "original12" else candidate
        raw = " ".join(map(str, profile["raw_results"]))
        lines.append(f"{tag} RAW {raw}")
        lines.append(f"{tag} FINAL_SCORES {' '.join(map(str, profile['final_scores']))}")
    (out / "counts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"all_ten_final_scores_equal": scores_equal,
                      "mirror_decision_equal": mirror_equal,
                      "deltas": report["deltas_candidate_minus_formal"]}, ensure_ascii=False, indent=2))
    counters_ok = all(profile[key] for profile in (formal, candidate) for key in (
        "cycle_conservation", "instruction_conservation", "stall_conservation",
        "scalar_load_conservation", "scalar_load_address_conservation", "scalar_store_address_conservation"))
    print("COUNTER_CONSERVATION", counters_ok)
    return 0 if scores_equal and first_words_equal and mirror_equal and counters_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
