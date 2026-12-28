#!/usr/bin/env python3
"""Trace the formal 10x10 CIFAR conv2 weight/activation traffic."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205"
FORMAL_HEADER = ROOT / "03_实验与结果/源码快照/cifar10x10_20261204__cifar_int8.h"
EXISTING_BENCH = ROOT / "03_实验与结果/源码快照/image_conv2_20261205__pynq_conv2_loads.v"
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
import toolchain_env as tc_env
TC = tc_env.find_toolchain_dir() or Path("")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_dir(firmware: Path) -> Path:
    for candidate in (firmware / "image10/src", firmware / "src"):
        if (candidate / "firmware.elf").is_file():
            return candidate
    raise FileNotFoundError(f"No image10/src/firmware.elf under {firmware}")


def nm_symbols(elf: Path, nm: Path) -> dict[str, dict]:
    text = subprocess.check_output([str(nm), "-S", str(elf)], text=True, encoding="utf-8", errors="replace")
    symbols = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        address, size, kind, name = parts
        start = int(address, 16)
        symbols[name] = {"start": start, "end": start + int(size, 16),
                         "size": int(size, 16), "kind": kind}
    conv = [name for name in symbols if name.startswith("at_cifar10_int8_op_conv2.")
            and "without" not in name]
    if not conv:
        conv = [name for name in symbols if name.startswith("at_cifar10_int8_op_conv2")
                and "without" not in name]
    if len(conv) != 1:
        raise RuntimeError(f"Expected one conv2 symbol, found {conv}")
    return {"conv2": conv[0], "all": symbols}


def compatibility_rtl(out: Path) -> Path:
    destination = out / "rtl_icarus_compat"
    destination.mkdir(parents=True, exist_ok=True)
    names = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
             "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh")
    for name in names:
        shutil.copy2(ROOT / "01_设计源码/处理器RTL" / name, destination / name)
    (destination / "board").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "01_设计源码/板级设计/epv32_pynq_top.v", destination / "board/epv32_pynq_top.v")
    path = destination / "epv32_epv.v"
    text = path.read_text(encoding="utf-8")
    old = "  reg          mrun;\n"
    if text.count(old) != 1:
        raise RuntimeError("The expected mrun declaration was not found exactly once")
    text = text.replace(old, "")
    anchor = "  wire [3:0]   mv_n    = i_rs2f[3:0];"
    if text.count(anchor) != 1:
        raise RuntimeError("The mrun insertion anchor was not found exactly once")
    text = text.replace(anchor, old + anchor)
    path.write_text(text, encoding="utf-8", newline="\n")
    (destination / "COMPAT_NOTE.txt").write_text(
        "Derived simulation-only copy. The sole edit is moving `reg mrun;` above its first use "
        "so Icarus 13 can elaborate the otherwise unchanged formal RTL.\n", encoding="utf-8")
    return destination


def make_trace_bench(out: Path) -> Path:
    text = EXISTING_BENCH.read_text(encoding="utf-8")
    replacements = {
        "  integer mac_stall = 0, load_stall = 0;":
            "  integer mac_stall = 0, load_stall = 0;\n"
            "  integer weight_vectors = 0, global_cycle = 0;\n"
            "  integer count_start_cycle = 0, count_end_cycle = 0;\n"
            "  integer weight_trace, activation_trace;",
        "  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;":
            "  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;\n"
            "  wire [1:0] trace_wc = dut.u_core.G_EPV.u_epv.G_MEMLAG.wc_d;\n"
            "  wire [31:0] trace_weight_address = load_base + {28'b0, trace_wc, 2'b00};\n"
            "  always @(posedge clk) global_cycle <= global_cycle + 1;",
        "        if (dut.u_core.mem_addr >= act_start && dut.u_core.mem_addr < act_end)\n"
        "          activation_reads <= activation_reads + 1;":
            "        if (dut.u_core.mem_addr >= act_start && dut.u_core.mem_addr < act_end) begin\n"
            "          $fdisplay(activation_trace, \"%0d,%0d,%08x,%08x\", activation_reads, global_cycle, active_pc, dut.u_core.mem_addr);\n"
            "          activation_reads <= activation_reads + 1;\n"
            "        end",
        "        count_start_stall <= dut.u_core.epv_prof_stall_cycles;":
            "        count_start_stall <= dut.u_core.epv_prof_stall_cycles;\n"
            "        count_start_cycle <= global_cycle;",
        "        if (using_weight) weight_words <= weight_words + 1;":
            "        if (using_weight) begin\n"
            "          $fdisplay(weight_trace, \"%0d,%0d,%08x,%08x,%0d\", weight_words, global_cycle, active_pc, trace_weight_address, trace_wc);\n"
            "          if (trace_wc == 0) weight_vectors <= weight_vectors + 1;\n"
            "          weight_words <= weight_words + 1;\n"
            "        end",
        "      count_end_stall <= dut.u_core.epv_prof_stall_cycles;":
            "      count_end_stall <= dut.u_core.epv_prof_stall_cycles;\n"
            "      count_end_cycle <= global_cycle;",
        "    $readmemh(\"../image10.mem\", image);":
            "    weight_trace = $fopen(\"weight_reads.csv\", \"w\");\n"
            "    activation_trace = $fopen(\"activation_reads.csv\", \"w\");\n"
            "    $fdisplay(weight_trace, \"read_index,cycle,pc,address,word_in_vector\");\n"
            "    $fdisplay(activation_trace, \"read_index,cycle,pc,address\");\n"
            "    $readmemh(\"../image10.mem\", image);",
        "    host_control = 32'h801f0000;": "    host_control = 32'h801f001f;",
        "    repeat (85000) @(negedge clk);": "    repeat (400000) @(negedge clk);",
        "    read_word(12'h204, value);":
            "    read_word(12'h204, value);",
        "    $display(\"conv2 activation_reads=%0d scalar_other_reads=%0d multiplier_words=%0d\",\n"
        "             activation_reads, scalar_other_reads, multiplier_words);":
            "    $display(\"conv2 activation_reads=%0d scalar_other_reads=%0d multiplier_words=%0d\",\n"
            "             activation_reads, scalar_other_reads, multiplier_words);\n"
            "    $display(\"conv2_pc_active_cycles=%0d weight_vectors=%0d firmware_conv2_cycles=%0d\",\n"
            "             count_end_cycle-count_start_cycle, weight_vectors, value);\n"
            "    $fclose(weight_trace);\n"
            "    $fclose(activation_trace);",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise RuntimeError(f"Trace-bench anchor count {text.count(old)} for {old[:70]!r}")
        text = text.replace(old, new)
    path = out / "trace_conv2.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def parse_measurements(text: str) -> dict:
    result = {}
    patterns = {
        "conv2_cycles": r"Conv2 cycles=(\d+)",
        "weight_words": r"weight_words=(\d+)",
        "other_words": r"other_words=(\d+)",
        "vector_words": r"vector_words=(\d+)",
        "vmac4": r"VMAC4=(\d+)",
        "vector_busy": r"vector_busy=(\d+)",
        "lvb_busy": r"LVB_busy=(\d+)",
        "vmac4_busy": r"VMAC4_busy=(\d+)",
        "activation_reads": r"conv2 activation_reads=(\d+)",
        "scalar_other_reads": r"scalar_other_reads=(\d+)",
        "multiplier_words": r"multiplier_words=(\d+)",
        "pc_active_cycles": r"conv2_pc_active_cycles=(\d+)",
        "weight_vectors": r"weight_vectors=(\d+)",
        "firmware_conv2_cycles": r"firmware_conv2_cycles=(\d+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            raise RuntimeError(f"Missing measurement {key} in {text[-1000:]}")
        result[key] = int(match.group(1))
    result["weight_lvb_events"] = result["weight_vectors"]
    result["other_lvb_events"] = result["other_words"] // 4
    result["total_lvb_events"] = result["vector_words"] // 4
    result["weight_stall_cycles"] = result["weight_lvb_events"] * 5
    result["other_stall_cycles"] = result["other_lvb_events"] * 5
    return result


def run_firmware(name: str, firmware: Path, out: Path, rtl: Path, bench: Path, nm: Path) -> dict:
    src = source_dir(firmware)
    folder = out / "sim" / name
    folder.mkdir(parents=True, exist_ok=True)

    shutil.copy2(out / "image10.mem", folder.parent / "image10.mem")
    for memory in ("firmware_lo.mem", "firmware_hi.mem"):
        shutil.copy2(src / memory, folder / memory)
    symbols = nm_symbols(src / "firmware.elf", nm)
    conv = symbols["all"][symbols["conv2"]]
    keys = ("entry", "end", "weights", "weights_end", "activations",
            "activations_end", "multipliers", "multipliers_end")
    weight_symbol = symbols["all"]["at_cifar10_int8_w_conv2"]
    activation_symbol = symbols["all"]["l1a"]
    multiplier_symbol = symbols["all"]["at_cifar10_int8_m_conv2"]
    ranges = ((conv["start"], conv["end"]), (weight_symbol["start"], weight_symbol["end"]),
              (activation_symbol["start"], activation_symbol["end"]),
              (multiplier_symbol["start"], multiplier_symbol["end"]))
    options = [f"+{key}={value:08x}" for key, value in zip(keys, sum(ranges, ()), strict=True)]
    simulator = (out / "profile.vvp").resolve()
    modules = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
               "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
    compile_command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                       "-I", str(rtl), "-o", str(simulator), str(bench),
                       *(str(rtl / item) for item in modules)]
    compiled = subprocess.run(compile_command, cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    (folder / "compile.log").write_text("$ " + " ".join(compile_command) + "\n" +
                                        compiled.stdout + compiled.stderr, encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(f"iverilog failed for {name}: {compiled.stderr}")
    run_command = ["vvp", str(simulator), *options]
    completed = subprocess.run(run_command, cwd=folder, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=300)
    (folder / "simulation.log").write_text("$ " + " ".join(run_command) + "\n" +
                                           completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"vvp failed for {name}: {completed.stdout}\n{completed.stderr}")
    measurements = parse_measurements(completed.stdout)
    measurements.update(name=name, firmware=str(src.relative_to(ROOT)),
                        firmware_sha256=sha256(src / "firmware.bin"),
                        elf_sha256=sha256(src / "firmware.elf"),
                        conv2_symbol=symbols["conv2"], conv2_bytes=conv["size"],
                        weight_start=weight_symbol["start"], weight_end=weight_symbol["end"],
                        activation_start=activation_symbol["start"], activation_end=activation_symbol["end"],
                        multiplier_start=multiplier_symbol["start"], multiplier_end=multiplier_symbol["end"])

    objdump = TC / "riscv64-unknown-elf-objdump.exe"
    disassembly = subprocess.check_output([str(objdump), "-d", f"--disassemble={symbols['conv2']}",
                                           str(src / "firmware.elf")], text=True, encoding="utf-8", errors="replace")
    (folder / "conv2_disassembly.txt").write_text(disassembly, encoding="utf-8")
    size = subprocess.check_output([str(TC / "riscv64-unknown-elf-size.exe"), str(src / "firmware.elf")],
                                   text=True, encoding="utf-8", errors="replace")
    (folder / "firmware_size.txt").write_text(size, encoding="utf-8")
    return measurements


def analyze_formal(out: Path, current_symbols: dict, measurements: list[dict]) -> dict:
    sys.path.insert(0, str(ROOT))
    from tools.autotile.ir import validate_graph
    from tools.autotile.parser import load_model
    from tools.autotile.search import TileConfig, search
    from tools.autotile.codegen import weight_arrays
    from dataclasses import replace

    model = load_model(str(FORMAL_HEADER), str(ROOT))
    layer = next(item for item in model.graph.layers if item.name == "conv2")
    plan = {name: TileConfig(**item) for name, item in search(model.graph)["selected"].items()}
    cfg = plan["conv2"]
    arrays = weight_arrays(model.graph, plan)
    packed = arrays["conv2"]["weights"]
    unique_words = len(packed) // 4
    blocks = [(y, x) for y in range(0, layer.spatial_out[0], 3)
              for x in range(0, layer.spatial_out[1], 2)]
    rows = []
    occurrences = Counter()
    vector_index = 0
    for oc_group in range(layer.channels_out // 4):
        for block_index, (y, x) in enumerate(blocks):
            for q in range(layer.channels_in // 4):
                for tap in range(9):


                    vector_word = (oc_group * 36 + tap * 4 + q) * 4
                    for lane in range(4):
                        word = vector_word + lane
                        occurrences[word] += 1
                        rows.append({"read_index": len(rows), "vector_index": vector_index,
                                     "oc_group": oc_group, "oc_base": oc_group * 4,
                                     "block_index": block_index, "block_y": y, "block_x": x,
                                     "q": q, "tap": tap, "weight_word_offset": word,
                                     "address_offset": word * 4,
                                     "repeat_index": occurrences[word]})
                    vector_index += 1
    schedule_path = out / "weight_access_model.csv"
    with schedule_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    current = next(item for item in measurements if item["name"] == "current")
    candidate_activation_no_reuse = (layer.positions * layer.channels_out * 9 *
                                      layer.channels_in // 4)
    candidate = {
        "name": "oc_q_tap_block_pixel_weight_stationary",
        "loop_order": "oc_group -> q -> tap -> spatial_block -> pixel",
        "spatial_blocks": [list(item) for item in blocks],
        "current_loop_order": "oc_group -> spatial_block -> q -> tap -> pixel",
        "current_weight_words": current["weight_words"],
        "current_weight_lvb_events": current["weight_lvb_events"],
        "unique_weight_words": unique_words,
        "unique_weight_lvb_events": unique_words // 4,
        "candidate_weight_words": unique_words,
        "candidate_weight_lvb_events": unique_words // 4,
        "saved_weight_words": current["weight_words"] - unique_words,
        "saved_weight_lvb_events": current["weight_lvb_events"] - unique_words // 4,
        "weight_wait_saved_upper_cycles": (current["weight_lvb_events"] - unique_words // 4) * 5,
        "candidate_total_vector_stall_cycles": (unique_words // 4 + current["other_lvb_events"]) * 5,
        "current_activation_reads_measured": current["activation_reads"],
        "candidate_activation_reads_if_no_cross_tap_reuse": candidate_activation_no_reuse,
        "extra_activation_reads_if_no_cross_tap_reuse": candidate_activation_no_reuse - current["activation_reads"],
        "net_cycle_upper_bound_after_extra_scalar_loads": (
            (current["weight_lvb_events"] - unique_words // 4) * 5
            - (candidate_activation_no_reuse - current["activation_reads"])),
        "registers": {"v0_v5": "six pixel accumulators", "v6": "one shared weight vector",
                      "v7": "multiplier", "vector_spills": 0},
        "main_cost": "Without a scalar/vector activation cache, q->tap->block reloads input words "
                     "that the current tile reuses across taps: +18,816 scalar activation loads "
                     "against at most 3,600 saved wait cycles, so the software-only candidate is "
                     "rejected without simulation (net upper bound -15,216 cycles).",
    }
    summary = {
        "formal_header": str(FORMAL_HEADER.relative_to(ROOT)),
        "formal_header_sha256": sha256(FORMAL_HEADER),
        "conv2": {"input_shape": list(layer.input_shape), "output_shape": list(layer.output_shape),
                  "kernel": list(layer.kernel), "stride": list(layer.stride),
                  "channels_in": layer.channels_in, "channels_out": layer.channels_out,
                  "lane_pack": cfg.lane_pack, "tile_width": 2, "tile_height": 3,
                  "spatial_blocks": [list(item) for item in blocks],
                  "packed_weight_bytes": len(packed), "unique_weight_words": unique_words,
                  "unique_weight_lvb_events": unique_words // 4,
                  "current_weight_words": current["weight_words"],
                  "current_weight_lvb_events": current["weight_lvb_events"],
                  "repeat_count_per_word": sorted(set(occurrences.values())),
                  "repeat_stride_vectors": 36, "repeat_stride_words": 144,
                  "hottest_pattern": "Each (oc_group,q,tap) 16-byte vector is read once in each of six "
                                     "(y,x) blocks: x=0,2,4 at y=0, then x=0,2,4 at y=3."},
        "addresses": {key: current_symbols["all"][key] for key in (
            "at_cifar10_int8_w_conv2", "at_cifar10_int8_b_conv2",
            "at_cifar10_int8_m_conv2", "l1a", "l2a")},
        "measurements": measurements,
        "candidate": candidate,
        "code_and_registers": {
            "current_conv2_bytes": current["conv2_bytes"],
            "vector_registers": {"v0_v5": "six accumulators", "v6": "weight", "v7": "multiplier"},
            "max_live_vector_registers": 7,
            "declared_spill_array_bytes": 32,
            "generated_conv2_svb_count": 0,
            "note": "at_spill[32] is declared by the generic emitter but the current conv2 body contains no SVB."
        },
        "cycle_accounting": {
            "existing_counter_15438_scope": "host/total testbench window",
            "firmware_15405_scope": "epv_rd_cycle around the conv2 call",
            "difference_cycles": 33,
            "epv_stall_cycles": current["vector_busy"],
            "weight_stall_cycles": current["weight_stall_cycles"],
            "other_stall_cycles": current["other_stall_cycles"],
            "stall_formula": "5 cycles per LVB; 892 LVB * 5 = 4460",
            "prefetch_feasible_on_current_rtl": False,
            "prefetch_reason": "The core freezes fetch/EX/MEM while idex_is_epv && epv_busy; VMAC4S cannot issue during LVB."
        },
    }
    write_json(out / "summary.json", summary)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["name", "conv2_cycles", "firmware_conv2_cycles", "pc_active_cycles",
                  "weight_words", "weight_lvb_events", "activation_reads", "vector_words",
                  "total_lvb_events", "vmac4", "vector_busy", "weight_stall_cycles",
                  "other_stall_cycles", "conv2_bytes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in measurements:
            writer.writerow({key: item[key] for key in fields})
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--firmware", action="append", metavar="NAME=PATH",
                        help="firmware bundle; repeat for comparisons")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--simulate-only", action="store_true")
    parser.add_argument("--nm", type=Path, default=TC / "riscv64-unknown-elf-nm.exe")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    firmwares = []
    if args.firmware:
        for item in args.firmware:
            name, path = item.split("=", 1)
            firmwares.append((name, Path(path).resolve()))
    else:
        firmwares = [
            ("fused_unpaired", out / "firmware/fused_unpaired_bundle"),
            ("current", out / "firmware/current_bundle"),
        ]
    measurements = []
    stored_measurements = out / "measurements.json"
    if not args.analyze_only:
        rtl = compatibility_rtl(out)
        bench = make_trace_bench(out)
        image_source = ROOT / "03_实验与结果/固件与内存镜像/cifar10_conv2_20261204__image10.mem"
        shutil.copy2(image_source, out / "image10.mem")
        for name, firmware in firmwares:
            if not source_dir(firmware).is_dir():
                raise FileNotFoundError(firmware)
            measurements.append(run_firmware(name, firmware, out, rtl, bench, args.nm))
            print(name, json.dumps(measurements[-1], ensure_ascii=False))
        write_json(stored_measurements, measurements)
    elif stored_measurements.is_file():
        measurements = json.loads(stored_measurements.read_text(encoding="utf-8"))
    if args.simulate_only:
        return 0
    current_dir = source_dir(dict(firmwares)["current"])
    symbols = nm_symbols(current_dir / "firmware.elf", args.nm)
    summary = analyze_formal(out, symbols, measurements)
    print("TRACE_CONV2_OK", json.dumps({
        "weight_words": summary["conv2"]["current_weight_words"],
        "unique_weight_words": summary["conv2"]["unique_weight_words"],
        "repeat_count": summary["conv2"]["repeat_count_per_word"],
        "weight_wait_saved_upper_cycles": summary["candidate"]["weight_wait_saved_upper_cycles"],
        "net_upper_after_extra_activation_loads": summary["candidate"]["net_cycle_upper_bound_after_extra_scalar_loads"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
