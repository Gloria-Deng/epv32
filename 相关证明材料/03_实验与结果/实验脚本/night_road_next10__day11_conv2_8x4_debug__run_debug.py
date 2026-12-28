#!/usr/bin/env python3
"""Run baseline and 8x4 debug firmware on the same real 12x12 input and dump layers."""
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
WORK = Path("E:/codexproject/day11_conv2_8x4_debug")
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
TC = Path("E:/msys64/ucrt64/bin")
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_conv1_4x4_20261206"))
from run_conv1_4x4_ab import compatibility_rtl, MODULES

KEYS = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
        "multipliers", "multipliers_end", "bias", "bias_end", "output", "output_end",
        "stack_start", "stack_end")
LOGICAL = {"L1": 1600, "L2": 1024, "POOL": 128, "SCORES": 16, "ACC": 2048, "SPILL": 256}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(elf: Path) -> dict[str, tuple[int, int]]:
    text = subprocess.check_output([str(TC / "riscv64-unknown-elf-nm.exe"), "-S", str(elf)],
                                   text=True, encoding="utf-8", errors="replace")
    table = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4:
            start = int(fields[0], 16)
            table[fields[3]] = (start, start + int(fields[1], 16))
    plain = subprocess.check_output([str(TC / "riscv64-unknown-elf-nm.exe"), str(elf)],
                                    text=True, encoding="utf-8", errors="replace")
    for line in plain.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == "__stack_top":
            start = int(fields[0], 16)
            table[fields[2]] = (start, start)
    return table


def first_instruction_pc(elf: Path, symbol: str, instruction_hex: str) -> int:
    text = subprocess.check_output([str(TC / "riscv64-unknown-elf-objdump.exe"), "-d",
                                    f"--disassemble={symbol}", str(elf)],
                                   text=True, encoding="utf-8", errors="replace")
    for line in text.splitlines():
        match = re.match(r"^([0-9a-fA-F]+):\s+([0-9a-fA-F]+)\s", line)
        if match and match.group(2).lower() == instruction_hex.lower():
            return int(match.group(1), 16)
    raise RuntimeError(f"instruction {instruction_hex} not found in {symbol}")


def make_bench(out: Path) -> Path:
    text = (HERE.parent / "day8_conv2_input_reuse/profile_candidate/conv2_profile_bench.v").read_text(encoding="utf-8")
    text = text.replace("  integer word, i;", "  integer word, i, rawfd, svbfd;\n  reg [1023:0] raw_path, svb_path;\n  reg [31:0] spill_pc, vmac_pc;\n  reg spill_captured = 0, vmac_pending = 0;")
    text = text.replace("  reg [31:0] scalar_addr;",
                        "  reg [31:0] scalar_addr;\n"
                        "  reg [31:0] l1_start, l2_start, pool_start, score_start, debug_ptr_addr;\n")
    anchor = "  initial begin\n    if (!$value$plusargs(\"entry=%h\", entry)"
    task = r'''  function [31:0] ram_word(input [31:0] address);
    begin
      if (address[15]) ram_word = dut.u_ram_hi.mem[(address - 32'h80008000) >> 2];
      else ram_word = dut.u_ram_lo.mem[(address - 32'h80000000) >> 2];
    end
  endfunction

  task dump_range(input [31:0] first, input [31:0] last);
    integer address;
    begin
      for (address = first; address < last; address = address + 4)
        $fdisplay(rawfd, "%08x %08x", address, ram_word(address));
    end
  endtask

  always @(posedge clk) begin
    if (vmac_pending) begin
      $fdisplay(svbfd, "A,%0d,%032h", active_index, dut.u_core.G_EPV.u_epv.vrf[15]);
      vmac_pending = 0;
    end
    if (active && dut.u_core.G_EPV.u_epv.c0_svb && dut.u_core.G_EPV.u_epv.o_done)
      $fdisplay(svbfd, "%0d,%08x,%08x,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr - 12, dut.u_core.G_EPV.u_epv.svb_src);
    if (active && dut.u_core.G_EPV.u_epv.o_mem_we)
      $fdisplay(svbfd, "W,%0d,%08x,%08x,%08x", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr, dut.u_core.G_EPV.u_epv.o_mem_wdata);
    if (dut.u_ram_hi.write_enable && dut.u_ram_hi.data_address >= 13'h0f48 && dut.u_ram_hi.data_address <= 13'h0f4f)
      $fdisplay(svbfd, "R,%0d,%08x,%08x,%08x", active_index, active_pc,
                32'h8000bd20 + {17'b0, dut.u_ram_hi.data_address - 13'h0f48, 2'b00},
                dut.u_ram_hi.data_in);
    if (active && dut.u_core.G_EPV.u_epv.c0_lvb && dut.u_core.G_EPV.u_epv.o_done) begin
      $fdisplay(svbfd, "L,%0d,%08x,%08x,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr - 12, dut.u_core.G_EPV.u_epv.macc_nxt);
      if (dut.u_core.G_EPV.u_epv.o_mem_addr - 12 == 32'h8000bd20)
        $fdisplay(svbfd, "D,%0d,%08x,%08x,%08x,%08x", active_index, active_pc,
                  dut.u_ram_hi.mem[13'h0f48], dut.u_ram_hi.mem[13'h0f49],
                  dut.u_ram_hi.mem[13'h0f4a], dut.u_ram_hi.mem[13'h0f4b]);
    end
    if (vmac_pc != 0 && active && active_pc == vmac_pc && dut.u_core.G_EPV.u_epv.o_done)
      $fdisplay(svbfd, "M,%0d,%08x,%032h,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.vrf[15], dut.u_core.G_EPV.u_epv.res_vec);
    if (vmac_pc != 0 && active && dut.u_core.G_EPV.u_epv.c1_mac4 && dut.u_core.G_EPV.u_epv.o_done &&
        dut.u_core.G_EPV.u_epv.vd_n == 15) begin
      $fdisplay(svbfd, "V,%0d,%08x,%08x,%032h,%032h,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.i_gpr1, dut.u_core.G_EPV.u_epv.vrf[15],
                dut.u_core.G_EPV.u_epv.vrf[16], dut.u_core.G_EPV.u_epv.res_vec);
      vmac_pending = 1;
    end
    if (spill_pc != 0 && active && active_pc == spill_pc && !spill_captured) begin
      spill_captured = 1;
      $fdisplay(rawfd, "SPILL %08x", dut.u_core.u_rf.rf[2] + 176);
      for (integer si = 0; si < 64; si = si + 1)
        $fdisplay(rawfd, "%08x %08x", dut.u_core.u_rf.rf[2] + 176 + si * 4,
                  ram_word(dut.u_core.u_rf.rf[2] + 176 + si * 4));
    end
  end

  initial begin
    if (!$value$plusargs("entry=%h", entry)'''
    if text.count(anchor) != 1:
        raise RuntimeError("bench initial anchor missing")
    text = text.replace(anchor, task)
    anchor = '    fd = $fopen(event_path, "w");'
    replacement = ('    if (!$value$plusargs("spill_pc=%h", spill_pc) || !$value$plusargs("vmac_pc=%h", vmac_pc) ||\n'
                   '        !$value$plusargs("raw_csv=%s", raw_path) ||\n'
                   '        !$value$plusargs("svb_csv=%s", svb_path) ||\n'
                   '        !$value$plusargs("l1=%h", l1_start) || !$value$plusargs("l2=%h", l2_start) ||\n'
                   '        !$value$plusargs("pool=%h", pool_start) || !$value$plusargs("scores=%h", score_start) ||\n'
                   '        !$value$plusargs("debug_ptr=%h", debug_ptr_addr))\n'
                   '      $fatal(1, "need raw dump plusargs");\n'
                   '    rawfd = $fopen(raw_path, "w");\n'
                   '    if (rawfd == 0) $fatal(1, "cannot open raw CSV");\n'
                   '    svbfd = $fopen(svb_path, "w");\n'
                   '    if (svbfd == 0) $fatal(1, "cannot open SVB CSV");\n'
                   '    $fdisplay(svbfd, "active_index,pc,base,source");\n'
                   '    fd = $fopen(event_path, "w");')
    if text.count(anchor) != 1:
        raise RuntimeError("bench fd anchor missing")
    text = text.replace(anchor, replacement)
    anchor = '        $fclose(fd);\n        $finish;'
    replacement = ('        $fdisplay(rawfd, "L1 %08x", l1_start); dump_range(l1_start, l1_start + 1600);\n'
                   '        $fdisplay(rawfd, "L2 %08x", l2_start); dump_range(l2_start, l2_start + 1024);\n'
                   '        $fdisplay(rawfd, "POOL %08x", pool_start); dump_range(pool_start, pool_start + 128);\n'
                   '        $fdisplay(rawfd, "SCORES %08x", score_start); dump_range(score_start, score_start + 16);\n'
                   '        $fdisplay(rawfd, "ACC %08x", ram_word(debug_ptr_addr));\n'
                   '        dump_range(ram_word(debug_ptr_addr), ram_word(debug_ptr_addr) + 2048);\n'
                   '        $fclose(rawfd);\n'
                   '        $fclose(svbfd);\n'
                   '        $fclose(fd);\n        $finish;')
    if text.count(anchor) != 1:
        raise RuntimeError("bench finish anchor missing")
    text = text.replace(anchor, replacement)
    path = out / "conv2_debug_bench.v"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def parse_raw(path: Path) -> dict[str, list[int]]:
    sections: dict[str, list[int]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if " " in line and line.split()[0] in LOGICAL:
            current = line.split()[0]
            sections[current] = []
        elif current:
            address, value = line.split()
            sections[current].append(int(value, 16))
    if "ACC" in sections and len(sections["ACC"]) == 520:
        sections["SPILL"] = sections["ACC"][512:]
        sections["ACC"] = sections["ACC"][:512]
    for name, count in LOGICAL.items():
        if name == "SPILL" and name not in sections:
            continue
        if len(sections.get(name, [])) != count // 4:
            raise RuntimeError(f"{path}: {name} word count {len(sections.get(name, []))}")
    return sections


def signed_bytes(words: list[int]) -> list[int]:
    raw = b"".join(word.to_bytes(4, "little") for word in words)
    return [value if value < 128 else value - 256 for value in raw]


def compare(name: str, before: list[int], after: list[int], shape: tuple[int, ...], channels: int):
    differences = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    result = {"name": name, "shape": list(shape), "compared": len(before),
              "different": len(differences), "equal": not differences}
    if differences:
        i = differences[0]
        if name == "conv2_accumulator":
            group, within = divmod(i, 128)
            pixel, channel = divmod(within, 4)
            y, x = divmod(pixel, 8)
            position = [group, y, x]
        else:
            pixel, channel = divmod(i, channels)
            spatial = shape[:-1]
            if len(spatial) == 2:
                y, x = divmod(pixel, spatial[1])
                position = [y, x]
            else:
                position = [pixel]
        result["first"] = {"flat_index": i, "position": position, "channel": channel,
                           "baseline": before[i], "candidate": after[i],
                           "delta": after[i] - before[i]}
        result["first_10"] = [{"flat_index": j, "baseline": before[j], "candidate": after[j]}
                               for j in differences[:10]]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(IMAGE, out / IMAGE.name)
    build_root = WORK / "sim_build"
    build_root.mkdir(parents=True, exist_ok=True)
    rtl = compatibility_rtl(build_root)
    bench = make_bench(build_root)
    simulator = build_root / "conv2_debug.vvp"
    command = ["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
               "-I", str(rtl), "-o", str(simulator), str(bench), *(str(rtl / item) for item in MODULES)]
    compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    (out / "compile.log").write_text("$ " + " ".join(command) + "\n" + compiled.stdout + compiled.stderr,
                                    encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)

    all_results = {}
    raw_sections = {}
    for tag in ("baseline", "candidate"):
        src = WORK / f"{tag}_debug"
        run = out / tag
        run.mkdir(exist_ok=True)
        for name in ("firmware_lo.mem", "firmware_hi.mem"):
            shutil.copyfile(src / name, run / name)
        shutil.copyfile(IMAGE, run / IMAGE.name)
        table = symbols(src / "firmware.elf")
        conv = [name for name in table if name.startswith("at_cifar10_int8_op_conv2.") and "without" not in name]
        if len(conv) != 1:
            raise RuntimeError(conv)
        top = table["__stack_top"][0]
        values = (*table[conv[0]], *table["at_cifar10_int8_w_conv2"], *table["l1a"],
                  *table["at_cifar10_int8_m_conv2"], *table["at_cifar10_int8_b_conv2"], *table["l2a"],
                  top - 2048, top)
        options = [f"+{key}={value:08x}" for key, value in zip(KEYS, values, strict=True)]
        spill_pc = first_instruction_pc(src / "firmware.elf", conv[0], "1d19092b") if tag == "candidate" else 0
        vmac_pc = 0x80002ca8 if tag == "candidate" else 0
        options += ["+frame_bytes=496", "+event_csv=active_cycles.csv", "+raw_csv=raw_memory.txt",
                    f"+spill_pc={spill_pc:08x}", f"+vmac_pc={vmac_pc:08x}", "+svb_csv=svb_trace.csv",
                    f"+l1={table['l1a'][0]:08x}", f"+l2={table['l2a'][0]:08x}",
                    f"+pool={table['pfa'][0]:08x}", f"+scores={table['lga'][0]:08x}",
                    f"+debug_ptr={table['at_debug_acc'][0]:08x}"]
        command = ["vvp", str(simulator), *options]
        proc = subprocess.run(command, cwd=run, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=900)
        (run / "simulation.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr,
                                           encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(proc.stdout[-2000:] + proc.stderr)
        result_line = next(line for line in proc.stdout.splitlines() if line.startswith("RESULTS "))
        raw = [int(value) for value in result_line.split()[1:15]]
        keys = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_score0", "first_score1", "first_score2",
                "mirror_decision", "mirror_cycles", "whole_image_cycles", "final_score0", "final_score1",
                "final_score2", "final_score3", "final_score4")
        sections = parse_raw(run / "raw_memory.txt")
        raw_sections[tag] = sections
        layers = {
            "l1": signed_bytes(sections["L1"]),
            "l2": signed_bytes(sections["L2"]),
            "pool": signed_bytes(sections["POOL"]),
            "scores": signed_bytes(sections["SCORES"]),
            "acc": [value if value < 2**31 else value - 2**32 for value in sections["ACC"]],
        }
        (run / "layers.json").write_text(json.dumps(layers, indent=2) + "\n", encoding="utf-8")
        all_results[tag] = {"results": dict(zip(keys, raw)), "raw_result_line": result_line,
                            "firmware_bytes": (src / "firmware.bin").stat().st_size,
                            "firmware_sha256": sha(src / "firmware.bin"),
                            "symbols": {name: table[name] for name in
                                        ("l1a", "l2a", "pfa", "lga", "at_debug_acc", conv[0])}}
        print(tag, result_line, flush=True)

    before, after = raw_sections["baseline"], raw_sections["candidate"]
    comparisons = [
        compare("conv1_output", signed_bytes(before["L1"]), signed_bytes(after["L1"]), (10, 10, 16), 16),
        compare("conv2_accumulator", [v if v < 2**31 else v - 2**32 for v in before["ACC"]],
                [v if v < 2**31 else v - 2**32 for v in after["ACC"]], (4, 8, 8, 4), 4),
        compare("conv2_requant_relu", signed_bytes(before["L2"]), signed_bytes(after["L2"]), (8, 8, 16), 16),
        compare("pool", signed_bytes(before["POOL"]), signed_bytes(after["POOL"]), (128,), 128),
        compare("scores", signed_bytes(before["SCORES"])[:10], signed_bytes(after["SCORES"])[:10], (10,), 10),
    ]
    report = {"input": str(IMAGE), "input_sha256": sha(IMAGE), "runs": all_results,
              "score_values": {
                  "baseline": signed_bytes(before["SCORES"])[:10],
                  "candidate": signed_bytes(after["SCORES"])[:10]},
              "comparisons": comparisons,
              "note": "Debug firmware disables the optional mirror pass; all dumped layers are from the original 12x12 input. Cycle numbers from these instrumented firmware are not used for cost."}
    (out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
