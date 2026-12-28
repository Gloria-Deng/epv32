#!/usr/bin/env python3
"""Run same-input Icarus A/B for the compile-time 36-entry weight buffer."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TC = Path("E:/msys64/ucrt64/bin")
BASE_BENCH = ROOT / "03_实验与结果/results/bench/night_road_next10/day8_conv2_input_reuse/profile_baseline/conv2_profile_bench.v"
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
           "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
KEYS = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
        "multipliers", "multipliers_end", "bias", "bias_end", "output", "output_end",
        "stack_start", "stack_end")
NAMES = ("weight_lvb", "bias_multiplier_lvb", "scalar_input_l1a", "vmac4s",
         "requant_relu_writeback", "other")
RESULT_KEYS = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_score0",
               "first_score1", "first_score2", "mirror_decision", "mirror_cycles",
               "whole_image_cycles", "final_score0", "final_score1", "final_score2",
               "final_score3", "final_score4")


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
    required = (conv[0], "at_cifar10_int8_w_conv2", "l1a", "l2a",
                "at_cifar10_int8_m_conv2", "at_cifar10_int8_b_conv2", "__stack_top")
    return conv[0], {name: table[name] for name in required}


def stack_frame(elf: Path, symbol: str):
    objdump = str(TC / "riscv64-unknown-elf-objdump.exe")
    text = subprocess.check_output([objdump, "-d", f"--disassemble={symbol}", str(elf)],
                                   text=True, encoding="utf-8", errors="replace")
    match = re.search(r"addi\s+sp,sp,-(\d+)", text)
    if not match:
        raise RuntimeError("conv2 fixed stack allocation not found")
    return int(match.group(1)), match.group(0)


def make_bench(out: Path) -> Path:
    text = BASE_BENCH.read_text(encoding="utf-8")
    text = text.replace("  integer active_index = 0, clock_cycle = 0, cat, fd, frame_bytes;",
                        "  integer active_index = 0, clock_cycle = 0, cat, fd, outcome_fd, frame_bytes;")
    text = text.replace("  reg [1023:0] event_path;",
                        "  reg [1023:0] event_path, outcome_path;")
    text = text.replace('        !$value$plusargs("frame_bytes=%d", frame_bytes) || !$value$plusargs("event_csv=%s", event_path))',
                        '        !$value$plusargs("frame_bytes=%d", frame_bytes) || !$value$plusargs("event_csv=%s", event_path) ||\n'
                        '        !$value$plusargs("outcome_csv=%s", outcome_path))')
    text = text.replace('    $fdisplay(fd, "active_index,clock_cycle,pc,instruction,category,stall,commit,scalar_addr,lvb_base");',
                        '    $fdisplay(fd, "active_index,clock_cycle,pc,instruction,category,stall,commit,scalar_addr,lvb_base");\n'
                        '    outcome_fd = $fopen(outcome_path, "w");\n'
                        '    if (outcome_fd == 0) $fatal(1, "cannot open outcome CSV");\n'
                        '    $fdisplay(outcome_fd, "event,address,hit");')
    anchor = "      if (dut.u_core.ex_commit) begin\n        if (is_lvb) begin\n          if (using_weight) weight_issues <= weight_issues + 1;"
    replacement = ("      if (dut.u_core.ex_commit) begin\n"
                   "        if (is_lvb) begin\n"
                   "`ifdef EPV_WBUF36_ENABLE\n"
                   "          if (using_weight) $fdisplay(outcome_fd, \"%0d,%08x,%0d\", weight_issues, class_base, dut.u_core.G_EPV.u_epv.u_wbuf36.hit);\n"
                   "`endif\n"
                   "          if (using_weight) weight_issues <= weight_issues + 1;")
    if text.count(anchor) != 1:
        raise RuntimeError("commit anchor changed")
    text = text.replace(anchor, replacement)
    old = '        $write("STACK %0d %0d %0d\\n", stack_start,stack_end,frame_bytes);\n        $fclose(fd);'
    new = ('        $write("STACK %0d %0d %0d\\n", stack_start,stack_end,frame_bytes);\n'
           '`ifdef EPV_WBUF36_ENABLE\n'
           '        $write("WBUF hits=%0d misses=%0d fills=%0d group_changes=%0d invalidations=%0d\\n",\n'
           '               dut.u_core.G_EPV.u_epv.u_wbuf36.hits, dut.u_core.G_EPV.u_epv.u_wbuf36.misses,\n'
           '               dut.u_core.G_EPV.u_epv.u_wbuf36.fills, dut.u_core.G_EPV.u_epv.u_wbuf36.group_changes,\n'
           '               dut.u_core.G_EPV.u_epv.u_wbuf36.invalidations);\n'
           '`endif\n'
           '        $writememh("l1a.hex", dut.u_ram_hi.mem, act_start[13:2], act_end[13:2] - 1);\n'
           '        $writememh("l2a.hex", dut.u_ram_hi.mem, output_start[13:2], output_end[13:2] - 1);\n'
           '        $fclose(outcome_fd);\n'
           '        $fclose(fd);')
    if text.count(old) != 1:
        raise RuntimeError("finish anchor changed")
    text = text.replace(old, new)
    path = out / "weight_buffer_bench.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def event_tables(out: Path):
    rows = list(csv.DictReader((out / "active_cycles.csv").open(encoding="utf-8")))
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
            writer.writerow(("event", "start_active_index", "end_active_index", "pc", "instruction",
                             "address", "cycles", "stall_cycles", "commits"))
            event = 0
            for group in groups:
                if not select(group):
                    continue
                event += 1
                first, last = group["rows"][0], group["rows"][-1]
                address = last["lvb_base"] if name.startswith("weight") else first["scalar_addr"]
                writer.writerow((event, first["active_index"], last["active_index"], first["pc"],
                                 first["instruction"], address, len(group["rows"]),
                                 sum(int(r["stall"]) for r in group["rows"]),
                                 sum(int(r["commit"]) for r in group["rows"])))
    instruction_counts = {}
    for group in cycle_groups:
        name = NAMES[int(group["rows"][0]["category"])]
        item = instruction_counts.setdefault(name, {"instructions": 0, "stall_cycles": 0, "cycles": 0})
        item["instructions"] += sum(int(r["commit"]) for r in group["rows"])
        item["stall_cycles"] += sum(int(r["stall"]) for r in group["rows"])
        item["cycles"] += len(group["rows"])
        item["issue_cycles"] = item["cycles"] - item["stall_cycles"]
    return instruction_counts, len(rows)


def unpack_scores(words):
    values = []
    for word in words:
        values.extend((word & 0xffff, (word >> 16) & 0xffff))
    return [value - 65536 if value & 0x8000 else value for value in values]


def run_arm(tag: str, src: Path, out: Path, bench: Path, simulator: Path, enabled: bool):
    folder = out / tag
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("firmware_lo.mem", "firmware_hi.mem"):
        shutil.copy2(src / name, folder / name)
    conv, ranges = symbols(src / "firmware.elf")
    top = ranges["__stack_top"][0]
    frame_bytes, frame_instruction = stack_frame(src / "firmware.elf", conv)
    values = (*ranges[conv], *ranges["at_cifar10_int8_w_conv2"], *ranges["l1a"],
              *ranges["at_cifar10_int8_m_conv2"], *ranges["at_cifar10_int8_b_conv2"],
              *ranges["l2a"], top - 2048, top)
    options = [f"+{key}={value:08x}" for key, value in zip(KEYS, values, strict=True)]
    options.extend((f"+frame_bytes={frame_bytes}", "+event_csv=active_cycles.csv",
                    "+outcome_csv=weight_lvb_outcomes.csv"))
    command = ["vvp", str(simulator), *options]
    proc = subprocess.run(command, cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=900)
    (folder / "simulation.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr,
                                            encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr)
    print(tag, proc.stdout, flush=True)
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
    results = dict(zip(RESULT_KEYS, raw, strict=True))
    from_cycles, cycle_rows = event_tables(folder)
    weight_events = list(csv.DictReader((folder / "weight_lvb_events.csv").open(encoding="utf-8")))
    input_events = list(csv.DictReader((folder / "input_l1a_read_events.csv").open(encoding="utf-8")))
    outcomes = []
    outcome_path = folder / "weight_lvb_outcomes.csv"
    if outcome_path.exists():
        outcomes = list(csv.DictReader(outcome_path.open(encoding="utf-8")))
    wbuf = {}
    for line in proc.stdout.splitlines():
        if line.startswith("WBUF "):
            wbuf = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}
    checks = {
        "cycle_conservation": sum(v["cycles"] for v in categories.values()) == totals["active_cycles"],
        "instruction_conservation": sum(v["instructions"] for v in categories.values()) == totals["commit_cycles"],
        "stall_conservation": sum(v["stall_cycles"] for v in categories.values()) == totals["stall_cycles"],
        "cycle_csv_rows": cycle_rows == totals["active_cycles"],
        "csv_reclassification_matches": from_cycles == categories,
        "active_equals_issue_plus_stall": totals["active_cycles"] == totals["commit_cycles"] + totals["stall_cycles"],
        "weight_event_csv_count": len(weight_events) == issues["weight"],
        "input_event_csv_count": len(input_events) == issues["input_lw"],
        "weight_event_csv_cycles": sum(int(row["cycles"]) for row in weight_events) == categories["weight_lvb"]["cycles"],
        "weight_event_csv_stalls": sum(int(row["stall_cycles"]) for row in weight_events) == categories["weight_lvb"]["stall_cycles"],
        "input_event_csv_cycles": sum(int(row["cycles"]) for row in input_events) == categories["scalar_input_l1a"]["cycles"],
        "input_event_csv_stalls": sum(int(row["stall_cycles"]) for row in input_events) == categories["scalar_input_l1a"]["stall_cycles"],
        "weight_addresses_remain_formal": all(ranges["at_cifar10_int8_w_conv2"][0] <= int(row["address"], 16) < ranges["at_cifar10_int8_w_conv2"][1] for row in weight_events),
    }
    if enabled:
        paired = list(zip(weight_events, outcomes, strict=True))
        hit_timing_ok = True
        miss_timing_ok = True
        for event, outcome in paired:
            if outcome["hit"] == "1":
                hit_timing_ok = hit_timing_ok and int(event["cycles"]) == 2 and int(event["stall_cycles"]) == 1
            else:
                miss_timing_ok = miss_timing_ok and int(event["cycles"]) == 6 and int(event["stall_cycles"]) == 5
        checks.update({
            "weight_outcome_count": len(outcomes) == issues["weight"] == 576,
            "buffer_hits": wbuf.get("hits") == 432,
            "buffer_misses": wbuf.get("misses") == 144,
            "buffer_fills": wbuf.get("fills") == 144,
            "buffer_group_changes": wbuf.get("group_changes") == 4,
            "memory_weight_events": totals["weight_events"] == 144,
            "memory_weight_words": issues["weight_words"] == 576,
            "outcome_addresses_match_events": [int(row["address"], 16) for row in outcomes] == [int(row["address"], 16) for row in weight_events],
            "hit_events_two_cycles": hit_timing_ok,
            "miss_events_six_cycles": miss_timing_ok,
        })
    report = {
        "tag": tag, "buffer_enabled": enabled, "source": str(src),
        "input": str(IMAGE), "input_sha256": sha(IMAGE),
        "firmware_bytes": (src / "firmware.bin").stat().st_size,
        "firmware_sha256": sha(src / "firmware.bin"),
        "conv2_symbol": conv, "addresses": ranges,
        "stack_frame": {"start": stack_observed[0], "end": stack_observed[1],
                        "bytes": stack_observed[2], "linker_stack_top": top,
                        "allocation_instruction": frame_instruction},
        "results": results, "final_ten_signed_scores": unpack_scores(raw[9:14]),
        "counters": totals, "categories": categories, "issues": issues,
        "buffer": wbuf, "checks": checks,
        "layer_files": {"l1a": "l1a.hex", "l2a": "l2a.hex"},
    }
    (folder / "profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise RuntimeError(f"{tag} checks failed: {checks}")
    return report


def move_intermediates(out: Path) -> None:
    """Keep only small reports and tables in the deliverable directory."""
    work_root = Path("E:/codexproject/day12_chip_work/sim_intermediates").resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    patterns = ("*.vvp", "*.mem", "*.hex", "active_cycles.csv", "weight_buffer_bench.v")
    for pattern in patterns:
        for source in out.rglob(pattern):
            if not source.is_file():
                continue
            destination = work_root / source.relative_to(out)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                destination.unlink()
            shutil.move(str(source), str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "sim")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = args.src.resolve()
    rtl = HERE / "research_rtl"
    shutil.copy2(IMAGE, out / IMAGE.name)
    bench = make_bench(out)
    reports = {}
    for tag, enabled in (("baseline", False), ("candidate", True)):
        simulator = out / f"weight_buffer_{tag}.vvp"
        command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                   "-I", str(rtl), "-o", str(simulator), str(bench),
                   *(str(rtl / item) for item in MODULES), str(rtl / "epv32_wbuf36.v")]
        if enabled:
            command.insert(2, "-DEPV_WBUF36_ENABLE")
        compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
        (out / f"compile_{tag}.log").write_text("$ " + " ".join(command) + "\n" + compiled.stdout + compiled.stderr,
                                                encoding="utf-8")
        if compiled.returncode:
            raise RuntimeError(compiled.stderr)
        reports[tag] = run_arm(tag, src, out, bench, simulator, enabled)
    before, after = reports["baseline"], reports["candidate"]
    comparisons = {}
    for layer in ("l1a", "l2a"):
        old = [line for line in (out / "baseline" / f"{layer}.hex").read_text(encoding="ascii").splitlines()
               if re.fullmatch(r"[0-9a-fA-F]{8}", line)]
        new = [line for line in (out / "candidate" / f"{layer}.hex").read_text(encoding="ascii").splitlines()
               if re.fullmatch(r"[0-9a-fA-F]{8}", line)]
        comparisons[layer] = {"words": len(old), "bytes": len(old) * 4, "equal": old == new,
                              "mismatches": sum(a != b for a, b in zip(old, new, strict=True))}
    score_equal = before["final_ten_signed_scores"] == after["final_ten_signed_scores"]
    first_equal = all(before["results"][key] == after["results"][key]
                      for key in ("first_score0", "first_score1", "first_score2", "mirror_decision", "mirror_cycles"))
    report = {
        "input_sha256": sha(IMAGE), "same_firmware": before["firmware_sha256"] == after["firmware_sha256"],
        "same_input": True, "firmware_sha256": before["firmware_sha256"],
        "baseline": before, "candidate": after,
        "layer_comparison": comparisons,
        "final_ten_scores_equal": score_equal, "first_pass_and_mirror_equal": first_equal,
        "conv2_cycle_delta": after["results"]["conv2_cycles"] - before["results"]["conv2_cycles"],
        "whole_image_cycle_delta": after["results"]["whole_image_cycles"] - before["results"]["whole_image_cycles"],
        "active_cycle_delta": after["counters"]["active_cycles"] - before["counters"]["active_cycles"],
        "stall_cycle_delta": after["counters"]["stall_cycles"] - before["counters"]["stall_cycles"],
        "weight_memory_word_delta": after["issues"]["weight_words"] - before["issues"]["weight_words"],
        "weight_lvb_instruction_delta": after["issues"]["weight"] - before["issues"]["weight"],
        "decision": "PENDING_RESOURCE_AND_TIMING",
    }
    (out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("layer_comparison", "final_ten_scores_equal",
          "first_pass_and_mirror_equal", "conv2_cycle_delta", "whole_image_cycle_delta",
          "active_cycle_delta", "stall_cycle_delta", "weight_memory_word_delta")}, ensure_ascii=False, indent=2))
    if not (score_equal and first_equal and all(item["equal"] for item in comparisons.values())):
        raise RuntimeError("correctness comparison failed")
    move_intermediates(out)


if __name__ == "__main__":
    main()
