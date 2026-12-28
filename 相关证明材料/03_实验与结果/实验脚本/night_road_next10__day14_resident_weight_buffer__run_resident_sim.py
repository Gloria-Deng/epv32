#!/usr/bin/env python3
"""Exercise all resident protocols and writable-input switching in Verilator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
import sys
sys.path.insert(0, str(ROOT / "flow"))
import toolchain_env as tc_env
DAY12 = HERE.parent / "day12_conv2_weight_buffer"
RTL = HERE / "rtl"
SOURCE = tc_env.default_work_dir("epv32_enhanced_rebuild_20261207/current12/shared")
WORK = tc_env.default_work_dir("day14_resident_weight_buffer/sim")
VERILATOR = tc_env.find_verilator_bin()
MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
           "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words_bytes(path, count):
    words = [int(line, 16) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(words) != count:
        raise RuntimeError(f"{path}: {len(words)} words, expected {count}")
    return b"".join(word.to_bytes(4, "little") for word in words)


def make_cases():
    original = words_bytes(ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem", 108)
    cases = []
    def add(name, mode, data, adaptive):
        path = WORK / f"{name}.mem"
        padded = data.ljust(512, b"\0")
        path.write_text("".join(f"{int.from_bytes(padded[i:i+4], 'little'):08x}\n"
                                for i in range(0, len(padded), 4)), encoding="ascii")
        cases.append({"name": name, "mode": mode, "adaptive": adaptive, "input": str(path),
                      "input_sha256": sha(path)})
    add("image10_original", 27, original, True)
    add("image10_zero", 27, bytes(300), True)
    add("image10_changed", 27, bytes([17]) * 300, True)
    add("image10_original_again", 27, original, True)
    add("image10_no_mirror", 27, original, False)
    add("image10_balanced", 26, original, True)
    add("image8_fast", 31, original[:192], True)
    add("image8_balanced", 29, original[:192], True)
    add("keyword_zero", 17, bytes(512), False)
    add("keyword_changed", 17, bytes([3]) * 512, False)
    add("keyword_zero_again", 17, bytes(512), False)
    add("image10_after_keyword", 27, original, True)
    for offset in (-12, -6, 6, 12, 24):
        variant = bytes((max(-128, min(127, value - 128 + offset)) & 0xff) for value in original)
        add(f"image10_offset_{offset}", 27, variant, True)
    with (WORK / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("name", "mode", "adaptive", "input", "input_sha256"))
        writer.writeheader()
        writer.writerows(cases)
    (WORK / "cases.txt").write_text("".join(
        f"{case['name']} {case['mode']} {int(case['adaptive'])} {case['input']}\n" for case in cases), encoding="ascii")
    return cases


def make_bench():
    text = r'''`timescale 1ns/1ps
module resident_tb;
  reg clk=0, axi_reset_n=0;
  reg [31:0] host_control=0;
  wire [31:0] host_status;
  wire led0;
  reg host_input_enable=0;
  reg [15:0] host_input_addr=0;
  reg [3:0] host_input_we=0;
  reg [31:0] host_input_data=0;
  wire [31:0] host_input_read;
  epv32_pynq_top #(.HOST_FEATURES(5), .HOST_ADDR_WIDTH(16)) dut(
    .clk(clk), .axi_reset_n(axi_reset_n), .host_control(host_control),
    .host_status(host_status), .led0(led0), .host_input_enable(host_input_enable),
    .host_input_addr(host_input_addr), .host_input_we(host_input_we),
    .host_input_data(host_input_data), .host_input_read(host_input_read));
  always #5 clk=~clk;
  integer fd, case_fd, cycles=0, timeout, address, index, tag=0, mode, adaptive, count;
  reg [1023:0] case_path, input_path, name;
  reg [31:0] pixels [0:127];
  reg [31:0] result [0:13];
  reg [31:0] expected_tag;
  task host_write(input integer addr, input reg [31:0] value);
    begin
      @(negedge clk); host_input_enable=1; host_input_addr=addr; host_input_we=4'hf; host_input_data=value;
      @(posedge clk); @(negedge clk); host_input_enable=0; host_input_we=0;
    end
  endtask
  task host_read(input integer addr);
    begin
      @(negedge clk); host_input_enable=1; host_input_addr=addr; host_input_we=0;
      @(posedge clk); @(negedge clk); host_input_enable=0;
    end
  endtask
  initial begin
    if (!$value$plusargs("cases=%s", case_path)) $fatal(1,"cases required");
    case_fd=$fopen(case_path,"r"); fd=$fopen("resident_results.csv","w");
    $fdisplay(fd,"name,l1,l2,pool_fc,score0,score1,score2,score3,score4,score5,score6,score7,score8,score9,counts,mirror_cycles,image_cycles,final0,final1,final2,final3,final4,final5,final6,final7,final8,final9");
    while (!$feof(case_fd)) begin
      count=$fscanf(case_fd,"%s %d %d %s\n",name,mode,adaptive,input_path);
      if (count == 4) begin
      $readmemh(input_path,pixels);
      @(negedge clk); host_control=0; axi_reset_n=1;
      for (index=0;index<128;index=index+1) begin
        if (index*4 < 512) host_write(index*4,pixels[index]);
      end
      tag=tag+1; expected_tag=tag | (adaptive ? 32'h80000000 : 0);
      @(negedge clk); host_control=32'h80000000 | (mode<<16);
      repeat(4) @(posedge clk);
      host_write(16'h200,expected_tag);
      timeout=0;
      while (timeout<200000) begin
        host_read(16'h204); if (host_input_read==expected_tag) timeout=200001; else timeout=timeout+1;
      end
      if (timeout!=200001) begin
        $display("TIMEOUT name=%0s pc=%08x rst=%b axi=%b request=%08x tag_in=%08x tag_out=%08x control=%08x read=%08x ifid=%08x idex=%08x",name,dut.u_core.pc,dut.rst_n,axi_reset_n,dut.u_core.G_EPV.u_epv.o_mem_addr,dut.continuous_image.tag_in,dut.continuous_image.tag_out,host_control,host_input_read,dut.u_core.ifid_pc,dut.u_core.idex_pc);
        $fatal(1,"timeout %0s",name);
      end
      for (index=0;index<6;index=index+1) begin host_read(16'h208+index*4); result[index]=host_input_read; end
      for (index=0;index<8;index=index+1) begin host_read(16'h228+index*4); result[index+6]=host_input_read; end
      $fwrite(fd,"%0s,%0d,%0d,%0d",name,result[0],result[1],result[2]);
      for (index=0;index<10;index=index+1) $fwrite(fd,",%0d",$signed(result[3+(index/4)][(index%4)*8 +: 8]));
      $fwrite(fd,",%0d,%0d,%0d",result[6],result[7],result[8]);
      for (index=0;index<10;index=index+1) $fwrite(fd,",%0d",$signed(result[9+(index/2)][(index%2)*16 +: 16]));
      $fwrite(fd,"\n");
`ifdef EPV_WBUF36_ENABLE
      $display("CASE %0s WBUF hits=%0d misses=%0d fills=%0d groups=%0d",name,
        dut.u_core.G_EPV.u_epv.u_wbuf36.hits,dut.u_core.G_EPV.u_epv.u_wbuf36.misses,
        dut.u_core.G_EPV.u_epv.u_wbuf36.fills,dut.u_core.G_EPV.u_epv.u_wbuf36.group_changes);
`endif
      @(negedge clk); host_control=0;
      repeat(8) @(posedge clk);
      end
    end
    $fclose(fd); $fclose(case_fd); $finish;
  end
  initial begin #2000000000; $fatal(1,"global timeout"); end
endmodule
'''
    (WORK / "resident_tb.v").write_text(text, encoding="utf-8")


def run(tag, enabled, cases, firmware=None, range_mode="resident"):
    folder = WORK / tag
    folder.mkdir(exist_ok=True)
    firmware = firmware or SOURCE / "resident.bin"
    image = firmware.read_bytes().ljust(48 * 1024, b"\0")
    for name, begin, end in (("firmware_lo.mem", 0, 32 * 1024), ("firmware_hi.mem", 32 * 1024, 48 * 1024)):
        (folder / name).write_text("".join(f"{int.from_bytes(image[i:i+4], 'little'):08x}\n"
                                           for i in range(begin, end, 4)), encoding="ascii")
    shutil.copy2(WORK / "cases.txt", folder / "cases.txt")
    for case in cases:
        shutil.copy2(case["input"], folder / Path(case["input"]).name)
    objdir = folder / "obj"
    shutil.copy2(HERE / "simulate_resident.cpp", folder / "simulate_resident.cpp")
    options = ["-DEPV_ENABLE_VREQ4_RELU", "-GHOST_FEATURES=5", "-GHOST_ADDR_WIDTH=16"]
    top_source = RTL / "board/epv32_pynq_top.v"
    if enabled:
        options.insert(0, "-DEPV_WBUF36_ENABLE")
        layout = json.loads((SOURCE / "resident_weight_layout.json").read_text(encoding="utf-8"))
        verified = json.loads((HERE / "layout_verification.json").read_text(encoding="utf-8"))
        ranges = []
        if range_mode == "independent":
            independent = verified["independent"]
            ranges.append((independent["address"], independent["address"] + independent["bytes"]))
        else:
            for name in ("image10", "image8"):
                item = layout["images"][name]
                ranges.append((item["address"], item["address"] + item["bytes"]))
        top_text = top_source.read_text(encoding="utf-8")
        for index, (start, end) in enumerate(ranges):
            for suffix, value in (("BASE", start), ("END", end)):
                old = f"parameter [31:0] WBUF{index}_{suffix} = 32'd0"
                if top_text.count(old) != 1:
                    raise RuntimeError(f"Simulation parameter anchor changed: {old}")
                top_text = top_text.replace(old, f"parameter [31:0] WBUF{index}_{suffix} = 32'd{value}")
        top_source = folder / "epv32_pynq_top_sim.v"
        top_source.write_text(top_text, encoding="utf-8")
    cflags = ["-CFLAGS", "-std=c++17"]
    if enabled:
        cflags.extend(("-CFLAGS", "-DEPV_WBUF36_ENABLE"))
    command = [str(VERILATOR), "--cc", "--exe", "--build", "-j", "4", "-Wno-fatal",
               "--top-module", "epv32_pynq_top", "--x-assign", "0", "--x-initial", "0", "--public-flat-rw",
               f"-I{RTL}", *options, *cflags, "--Mdir", str(objdir),
               *(str(top_source if item == "board/epv32_pynq_top.v" else RTL / item) for item in MODULES), str(RTL / "epv32_wbuf36.v"),
               str(folder / "simulate_resident.cpp")]
    proc = subprocess.run(command, cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=900)
    (folder / "compile.log").write_text("$ " + " ".join(command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stderr[-4000:])
    executable = objdir / "Vepv32_pynq_top.exe"
    lines = ["name,l1,l2,pool_fc," + ",".join(f"score{i}" for i in range(10)) +
             ",counts,mirror_cycles,image_cycles," + ",".join(f"final{i}" for i in range(10))]
    log, counters = [], {}
    for case in cases:
        argv = [str(executable), case["name"], str(case["mode"]), str(int(case["adaptive"])), case["input"]]
        proc = subprocess.run(argv, cwd=folder, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120)
        log.append("$ " + " ".join(argv) + "\n" + proc.stdout + proc.stderr)
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        lines.append(proc.stdout.strip())
        state = next((line for line in proc.stderr.splitlines() if line.startswith("STATE ")), "")
        match = re.search(r"WBUF hits=(\d+) misses=(\d+) fills=(\d+) groups=(\d+)", state)
        counters[case["name"]] = dict(zip(("hits", "misses", "fills", "groups"), map(int, match.groups()), strict=True)) if match else {}
    (folder / "simulation.log").write_text("\n".join(log), encoding="utf-8")
    (folder / "resident_results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = list(csv.DictReader((folder / "resident_results.csv").open(encoding="utf-8")))
    print(tag, [(row["name"], row["l1"], row["l2"], row["pool_fc"], row["counts"], row["mirror_cycles"]) for row in rows], flush=True)
    return {"rows": rows, "counters": counters, "log": "\n".join(log), "resident_sha256": sha(firmware),
            "csv_path": str(folder / "resident_results.csv"), "csv_sha256": sha(folder / "resident_results.csv")}


def main():
    global SOURCE, WORK, VERILATOR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--verilator", type=Path, default=VERILATOR)
    args = parser.parse_args()
    SOURCE, WORK, VERILATOR = args.source, args.work_root, args.verilator
    os.environ.update(tc_env.build_subprocess_env(
        {"VERILATOR_ROOT": tc_env.find_verilator_root(VERILATOR) or str(VERILATOR.parent.parent / "share/verilator")},
        include_verilator=True,
    ))
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    cases = make_cases()
    if os.environ.get("SIM_QUICK"):
        cases = cases[:1]
        (WORK / "cases.txt").write_text("".join(
            f"{case['name']} {case['mode']} {int(case['adaptive'])} {case['input']}\n" for case in cases), encoding="ascii")
    formal = run("formal", False, cases)
    candidate = run("candidate", True, cases)
    independent_case = {"name": "independent_image10", "mode": 31, "adaptive": True,
                        "input": str(WORK / "image10_original.mem")}
    independent_firmware = SOURCE.parent / "image10/src/firmware.bin"
    formal_independent = run("formal_independent", False, [independent_case], firmware=independent_firmware)
    independent = run("candidate_independent", True, [independent_case], firmware=independent_firmware,
                      range_mode="independent")
    independent_row = independent["rows"][0]
    independent_counters = independent["counters"]["independent_image10"]
    by_name = lambda report: {row["name"]: row for row in report["rows"]}
    before, after = by_name(formal), by_name(candidate)
    counters = candidate["counters"]
    checks = {
        "all_cases_completed": len(before) == len(after) == len(cases),
        "writable_image_changes_scores": [before["image10_original"][f"score{i}"] for i in range(10)] != [before["image10_zero"][f"score{i}"] for i in range(10)],
        "writable_keyword_changes_scores": [before["keyword_zero"][f"score{i}"] for i in range(10)] != [before["keyword_changed"][f"score{i}"] for i in range(10)],
        "keyword_reload_same": all(before["keyword_zero"][key] == before["keyword_zero_again"][key]
            for key in before["keyword_zero"] if key != "name"),
        "image_after_keyword_same": all(before["image10_original"][key] == before["image10_after_keyword"][key]
            for key in before["image10_original"] if key != "name"),
        "mirror_triggered": any(int(row["counts"]) & 255 == 2 for row in formal["rows"]),
        "mirror_not_triggered": any(int(row["counts"]) & 255 == 1 for row in formal["rows"]),
        "all_rtl_outputs_equal": all(all(before[name][key] == after[name][key] for key in
            ("name", "pool_fc", "counts", *(f"score{i}" for i in range(10)),
             *(f"final{i}" for i in range(10)))) for name in before),
        "conv1_cycles_unchanged": all(before[name]["l1"] == after[name]["l1"] for name in before),
        "keyword_cycles_unchanged": all(before[name]["pool_fc"] == after[name]["pool_fc"]
             for name in before if name.startswith("keyword")),
        "range_outside_keyword_no_buffer_activity": all(all(value == 0 for value in counters[name].values())
             for name in counters if name.startswith("keyword")),
        "image10_hit_432_miss_144": counters["image10_original"] == {"hits": 432, "misses": 144, "fills": 144, "groups": 4},
        "image8_access_pattern_no_cycle_change": before["image8_fast"]["l2"] == after["image8_fast"]["l2"] and counters["image8_fast"]["hits"] == 0,
        "independent_hit_432_miss_144": independent_counters == {"hits": 432, "misses": 144, "fills": 144, "groups": 4},
        "image10_reference_scores": [before["image10_original"][f"score{i}"] for i in range(10)] == ["23","53","-26","-53","-52","-71","-72","-56","33","37"],
        "independent_image10_scores": [independent_row[f"score{i}"] for i in range(10)] == ["23","53","-26","-53","-52","-71","-72","-56","33","37"],
        "independent_image10_conv2_17395": independent_row["l2"] == "17395",
        "independent_image10_whole_34776": independent_row["image_cycles"] == "34776",
        "independent_formal_candidate_scores_equal": all(formal_independent["rows"][0][key] == independent_row[key]
            for key in (*(f"score{i}" for i in range(10)), *(f"final{i}" for i in range(10)))),
        "independent_cycle_gain_1728": int(formal_independent["rows"][0]["l2"]) - int(independent_row["l2"]) == 1728,
    }
    for name in ("image10_original", "image10_balanced", "image10_after_keyword"):
        checks[f"{name}_cycle_gain"] = int(before[name]["l2"]) - int(after[name]["l2"]) == 1728
    report = {"formal": formal, "candidate": candidate, "independent_image10": independent_row,
              "formal_independent": formal_independent, "independent_counters": independent_counters, "checks": checks,
              "all_passed": all(checks.values()), "firmware_sha256": sha(SOURCE / "resident.bin")}
    (HERE / "simulation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2), flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
