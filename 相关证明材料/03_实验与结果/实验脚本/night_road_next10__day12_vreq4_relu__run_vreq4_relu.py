#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the default EPV comparison and an opt-in production VREQ4.RELU comparison.

The public comparator and RTL are imported read-only.  All generated files go to
--work (normally E:/codexproject/day12_vreq4_work), except the small JSON/CSV/log
reports beside this script.  The production arm compiles the public RTL with the
same +define+EPV_ENABLE_VREQ4_RELU used by the PYNQ production build and runs the
archived production firmware that already contains fused requantization/ReLU.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "flow"))
import toolchain_env as tc_env

DEFAULT_WORK = tc_env.default_work_dir("day12_vreq4_work")
PRODUCTION_SRC = ROOT / "03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206"
PRODUCTION_FIRMWARE = PRODUCTION_SRC / "candidate_firmware.bin"
PRODUCTION_NAME = "conv2_4x4_bias_reuse_candidate"
PRODUCTION_ARCHIVE = PRODUCTION_NAME + "_production_vreq4_relu"
VERILATOR = tc_env.find_verilator_bin()
VERILATOR_ROOT = tc_env.find_verilator_root(VERILATOR) or ""
GCC = tc_env.find_tool("g++") or Path("g++")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_command(command, *, cwd: Path, log: Path, env=None, timeout=1800):
    merged = tc_env.build_subprocess_env(env, include_verilator=True)
    if VERILATOR_ROOT:
        merged.setdefault("VERILATOR_ROOT", VERILATOR_ROOT)
    started = time.time()
    proc = subprocess.run([str(item) for item in command], cwd=cwd, env=merged,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout)
    text = proc.stdout.decode("utf-8", "replace")
    log.write_text("$ " + " ".join(str(item) for item in command) + "\n"
                   + "cwd=" + str(cwd) + "\n" + text, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError("command failed rc=%d log=%s\n%s" %
                           (proc.returncode, log, text[-4000:]))
    return text, time.time() - started


def prepare_project(work: Path):
    project = work / "project"
    project.mkdir(parents=True, exist_ok=True)
    for name in ("rtl", "sw", "tb"):
        target = project / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(ROOT / name, target)
    return project


def import_comparator(project: Path, simulator: Path):
    sys.path.insert(0, str(ROOT / "flow"))
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "02_验证与工具/tb/golden"))
    import rt
    import iss_compare_epv as comparator
    comparator.ROOT = str(project)
    rt.ROOT = str(project)
    rt.RES = str(project / "results")
    rt.REFS = str(ROOT / "04_数据与参考/refs/riscv-tests")
    rt.SIM = str(simulator)
    return rt, comparator


def build_production_simulator(work: Path, project: Path):
    out = work / "production_sim"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    executable = out / "epv32sim_production_vreq4_relu.exe"
    command = [VERILATOR, "--cc", "--exe", "--build", "-j", "4",
               "--Mdir", str(out), "-I" + str(project / "rtl"),
               "-CFLAGS", "-O2 -std=c++17 -I" + str(project / "rtl"),
               "-Wall", "-Wno-DECLFILENAME", "-Wno-UNUSED", "-Wno-fatal",
               "--top-module", "epv32_trace_top",
               "--x-assign", "0", "--x-initial", "0", "--trace",
               "+define+EPV_ENABLE_VREQ4_RELU",
               project / "01_设计源码/rtl/epv32_soc.v", project / "01_设计源码/rtl/epv32_core.v",
               project / "01_设计源码/rtl/epv32_alu.v", project / "01_设计源码/rtl/epv32_rf.v",
               project / "01_设计源码/rtl/epv32_muldiv.v", project / "01_设计源码/rtl/epv32_epv.v",
               project / "01_设计源码/rtl/epv32_csr.v", project / "01_设计源码/rtl/epv32_ram.v",
               project / "02_验证与工具/tb/epv32_trace_top.v", project / "02_验证与工具/tb/sim_main.cpp",
               "-o", executable.name]
    env = dict(os.environ)
    env["VERILATOR_ROOT"] = VERILATOR_ROOT
    text, wall = run_command(command, cwd=project, log=HERE / "logs_build_production_sim.txt",
                             env=env)
    if not executable.is_file():
        raise RuntimeError("production simulator was not produced")
    for garbage in out.rglob("*.gch"):
        garbage.unlink()
    return executable, {"command": [str(item) for item in command],
                        "wall_s": round(wall, 3), "sha256": sha256(executable),
                        "macro": "+define+EPV_ENABLE_VREQ4_RELU",
                        "log": "logs_build_production_sim.txt"}


def u32m(value):
    return value & 0xFFFFFFFF


def run_iss_production(binf: Path, tohost: int, max_steps: int, comparator, epv_iss):
    """Same R/S/E/T/B projections as flow/iss_compare_epv.py, with production ReLU enabled."""
    image = binf.read_bytes()
    iss = epv_iss.ISS(enable_epv=True, tmac_enable=True, requant_relu_enable=True)
    iss.reset(comparator.BASE)
    iss.load_image(comparator.BASE, image)
    r, s, e, t, b = [], [], [], [], []
    masked = {}
    dev_pcs = set()
    steps = 0
    reason = "max_steps"
    while steps < max_steps:
        steps += 1
        pc0 = iss.pc & 0xFFFFFFFF
        w0 = iss.ram.get((pc0 - comparator.BASE) >> 2, 0) or 0
        rs1_val = iss.regs[(w0 >> 15) & 31] if (w0 & 0x7F) == comparator.OP_LOAD else None
        try:
            sr = iss.step()
        except epv_iss.SimHalt as halt:
            reason = "halt:%d" % (halt.value if halt.value is not None else -1)
            break
        if sr.retired and sr.rd is not None:
            record = (sr.pc & 0xFFFFFFFF, sr.rd, sr.wdata & 0xFFFFFFFF)
            r.append(record)
            if rs1_val is not None:
                device = comparator.dev_of(u32m(rs1_val + comparator.imm_i(w0)))
                if device:
                    masked[device] = masked.get(device, 0) + 1
                    dev_pcs.add(sr.pc & 0xFFFFFFFF)
        if sr.retired and sr.epv:
            written = len(sr.vregs_written)
            vd = sr.vregs_written[0] if written else 0
            value = iss.vregs[vd] if written else 0
            e.append((sr.pc & 0xFFFFFFFF, int(written), int(vd),
                      (value >> 96) & 0xFFFFFFFF, (value >> 64) & 0xFFFFFFFF,
                      (value >> 32) & 0xFFFFFFFF, value & 0xFFFFFFFF,
                      int(sr.vcfg_written), iss.vcfg & 0xFFFFFFFF))
        if sr.trap is not None:
            t.append((sr.trap.pc & 0xFFFFFFFF, sr.trap.mcause & 0xFFFFFFFF,
                      sr.trap.tval & 0xFFFFFFFF, sr.trap.target & 0xFFFFFFFF))
        for address, data, be in (sr.bus_stores or []):
            b.append((address & 0xFFFFFFFF, data & 0xFFFFFFFF, be))
        for address, data, be in (sr.stores or []):
            device = comparator.dev_of(address)
            if device == "SYSC" and data:
                reason = "sysc_commit:%d" % data
                continue
            if device == "SYSC":
                continue
            s.append((address & 0xFFFFFFFF, data & 0xFFFFFFFF, be))
        if tohost and (iss._ram_peek(tohost) or 0) != 0:
            reason = "tohost"
            break
    return r, s, e, t, b, {
        "steps": steps, "reason": reason, "image_bytes": len(image),
        "device_reads": masked, "device_read_pcs": sorted(dev_pcs),
        "uart_text": bytes(iss.uart_tx).decode("latin1"),
    }, image


def parse_logits(text: str):
    matches = re.findall(r"LOGITS=([^\r\n]+)", text)
    if not matches:
        return None
    return [int(item) for item in matches[-1].split()]


def mnemonic_at(pc: int, image: bytes, table):
    offset = (pc - 0x80000000) >> 2
    if offset < 0 or (offset + 1) * 4 > len(image):
        return None
    return comparator_classify(struct.unpack_from("<I", image, offset * 4)[0], table)


def comparator_classify(word, table):
    opcode = word & 0x7F
    for name, (group, kind, selector) in table.items():
        if opcode != group:
            continue
        if kind == "funct3" and ((word >> 12) & 7) == selector:
            return name
        if kind == "funct7" and ((word >> 25) & 0x7F) == selector:
            return name
    return None


def production_compare(work: Path, project: Path, simulator: Path,
                       rt, comparator, epv_iss, table, max_steps: int, execution):
    firmware = PRODUCTION_FIRMWARE
    if not firmware.is_file():
        raise RuntimeError("archived production firmware is missing: " + str(firmware))
    # This firmware terminates through crt0's SYSC COMMIT write, so no tohost
    # symbol is needed.  RTL and ISS receive the exact same flat image.
    symbols = {}
    rt.BUILD_INPUTS.clear()
    result = rt.run_sim(PRODUCTION_NAME, str(firmware), symbols, max_cyc=20_000_000,
                        aname=PRODUCTION_ARCHIVE)
    write_json(HERE / "production_rtl_result.json", result)
    verdict = rt.verdict(result)[0]
    trace = project / "03_实验与结果/results/trace" / (PRODUCTION_ARCHIVE + ".txt")
    rtl_r, rtl_s, rtl_e, rtl_t, rtl_b = comparator.read_rtl(str(trace))
    iss_r, iss_s, iss_e, iss_t, iss_b, info, image = run_iss_production(
        firmware, symbols.get("tohost", 0), max_steps, comparator, epv_iss)
    divergences = {
        "reg": comparator.first_div(rtl_r, iss_r),
        "store": comparator.first_div(rtl_s, iss_s),
        "epv": comparator.first_div(rtl_e, iss_e),
        "trap": comparator.first_div(rtl_t, iss_t),
        "epv_bus": comparator.first_div(rtl_b, iss_b),
    }
    rtl_coverage = comparator.coverage(rtl_e, image, table)
    iss_coverage = comparator.coverage(iss_e, image, table)
    rtl_logits = parse_logits(result.get("uart", ""))
    iss_logits = parse_logits(info["uart_text"])
    complete = (verdict == "PASS" and
                (info["reason"] == "tohost" or info["reason"] == "halt:0" or
                 info["reason"] == "sysc_commit:0"))
    rtl_relu = [(index, record) for index, record in enumerate(rtl_e)
                if mnemonic_at(record[0], image, table) == "VREQ4_RELU"]
    iss_relu = [(index, record) for index, record in enumerate(iss_e)
                if mnemonic_at(record[0], image, table) == "VREQ4_RELU"]
    static_words = {}
    for offset in range(0, len(image) - 3, 4):
        name = comparator_classify(struct.unpack_from("<I", image, offset)[0], table)
        if name:
            static_words[name] = static_words.get(name, 0) + 1
    raw_lines = []
    for sequence, ((rtl_index, rtl_record), (iss_index, iss_record)) in enumerate(
            zip(rtl_relu, iss_relu), 1):
        raw_lines.append("record=%d rtl_epv_index=%d iss_epv_index=%d" %
                         (sequence, rtl_index, iss_index))
        raw_lines.append("RTL E %08x %d %d %08x %08x %08x %08x %d %08x" % rtl_record)
        raw_lines.append("ISS E %08x %d %d %08x %08x %08x %08x %d %08x" % iss_record)
    raw_lines.append("RTL_FINAL_LOGITS " + repr(parse_logits(result.get("uart", ""))))
    raw_lines.append("ISS_FINAL_LOGITS " + repr(parse_logits(info["uart_text"])))
    raw_lines.append("UART_AGREE " + str(result.get("uart", "") == info["uart_text"]))
    (HERE / "logs_production_vreq4_relu.txt").write_text(
        "\n".join(raw_lines) + "\n", encoding="utf-8")
    row = {
        "test": PRODUCTION_NAME,
        "configuration": "production PYNQ firmware + RTL +define+EPV_ENABLE_VREQ4_RELU",
        "firmware_source": str(firmware.relative_to(ROOT)).replace("\\", "/"),
        "firmware_sha256": sha256(firmware), "firmware_bytes": firmware.stat().st_size,
        "image_sha256": sha256(firmware),
        "input": "built-in CIFAR sample 0 contained in the identical firmware image",
        "rtl_commits": len(rtl_r), "iss_commits": len(iss_r),
        "rtl_stores": len(rtl_s), "iss_stores": len(iss_s),
        "rtl_epv_records": len(rtl_e), "iss_epv_records": len(iss_e),
        "rtl_traps": len(rtl_t), "iss_traps": len(iss_t),
        "rtl_epv_bus_beats": len(rtl_b), "iss_epv_bus_beats": len(iss_b),
        "rtl_verdict": verdict, "iss_stop": info["reason"],
        "terminated_complete": complete,
        "device_reads": info["device_reads"],
        "device_reads_total": sum(info["device_reads"].values()),
        "agree_reg": divergences["reg"] is None,
        "agree_store": divergences["store"] is None,
        "agree_epv": divergences["epv"] is None,
        "agree_trap": divergences["trap"] is None,
        "agree_epv_bus": divergences["epv_bus"] is None,
        "divergence_indices": divergences,
        "epv_by_mnemonic": rtl_coverage, "iss_epv_by_mnemonic": iss_coverage,
        "image_word_decode_counts": static_words,
        "vreq4_relu_dynamic_rtl": len(rtl_relu),
        "vreq4_relu_dynamic_iss": len(iss_relu),
        "vreq4_relu_vectors_agree": [item[1] for item in rtl_relu] == [item[1] for item in iss_relu],
        "rtl_final_logits": rtl_logits, "iss_final_logits": iss_logits,
        "final_logits_agree": rtl_logits == iss_logits,
        "uart_agree": result.get("uart", "") == info["uart_text"],
        "rtl_uart": result.get("uart", ""), "iss_uart": info["uart_text"],
        "rtl_cycles": result.get("cycles"), "rtl_retired": result.get("retired"),
        "rtl_stop_reason": result.get("stop_reason"),
        "rtl_commit_val": result.get("commit_val"),
        "iss_steps": info["steps"],
        "vreq4_relu_records": [
            {"sequence": sequence, "epv_record_index": index, "pc": "0x%08x" % record[0],
             "vwr": record[1], "vd": record[2],
             "v127_96": "%08x" % record[3], "v95_64": "%08x" % record[4],
             "v63_32": "%08x" % record[5], "v31_0": "%08x" % record[6],
             "vcfg_written": record[7], "vcfg": "%08x" % record[8]}
            for sequence, (index, record) in enumerate(rtl_relu, 1)
        ],
    }
    all_agree = (all(row[key] for key in ("agree_reg", "agree_store", "agree_epv",
                                          "agree_trap", "agree_epv_bus",
                                          "terminated_complete", "final_logits_agree",
                                          "uart_agree", "vreq4_relu_vectors_agree"))
                 and len(rtl_relu) == len(iss_relu) and len(rtl_relu) > 0)
    report = {
        "suite": "epv_production_vreq4_relu",
        "execution": execution,
        "all_agree": all_agree,
        "production_macro": "+define+EPV_ENABLE_VREQ4_RELU",
        "iss_requant_relu_enable": True,
        "firmware": {"path": row["firmware_source"], "sha256": row["firmware_sha256"],
                     "bytes": row["firmware_bytes"]},
        "simulator": {"sha256": sha256(simulator), "path": str(simulator)},
        "sources": {"rtl_sha256": result.get("rtl_sha256"),
                    "simulator_sha256": sha256(simulator),
                    "golden_iss_sha256": rt.sha16(str(ROOT / "02_验证与工具/tb/golden/epv_iss.py")),
                    "comparator_sha256": rt.sha16(str(ROOT / "02_验证与工具/flow/iss_compare_epv.py"))},
        "rows": [row],
        "method": {
            "program": "identical firmware.bin loaded by RTL and ISS",
            "input": "built-in sample 0; no separate host input",
            "projections": ["R", "S", "E", "T", "B"],
            "final_output": "last LOGITS line and complete UART byte stream",
            "vreq4_relu": "every E record whose PC decodes to CUSTOM1 funct7=14",
        },
    }
    write_json(HERE / "production_epv.json", report)
    return report, (rtl_e, iss_e, image, table)


def default_run(project: Path, simulator: Path, execution):
    rt, comparator = import_comparator(project, simulator)
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(ROOT / "02_验证与工具/flow/iss_compare_epv.py")]
        code = comparator.main()
    finally:
        sys.argv = old_argv
    source = project / "03_实验与结果/results/isco_probe/epv.json"
    if not source.is_file():
        raise RuntimeError("default comparator did not produce " + str(source))
    report = json.loads(source.read_text(encoding="utf-8"))
    report["execution"] = execution
    write_json(HERE / "default_epv.json", report)
    if code != 0:
        raise RuntimeError("default comparator returned %d" % code)
    return report, rt, comparator


def write_reports(default, production, work: Path, project: Path,
                  rt, comparator, epv_iss, production_trace):
    table = comparator.decode_table()
    default_seen = default.get("epv_seen", {})
    production_seen = production["rows"][0]["epv_by_mnemonic"]
    combined = {name: default_seen.get(name, 0) + production_seen.get(name, 0)
                for name in table}
    missing = [name for name, count in combined.items() if count <= 0]
    rtl_e, iss_e, image, _ = production_trace
    first_records = {}
    for label, archive in (("default", project / "03_实验与结果/results/trace"),
                           ("production", project / "03_实验与结果/results/trace")):
        for path in sorted(archive.glob("*_epvisco.txt" if label == "default" else
                                       "*_production_vreq4_relu.txt")):
            _, _, records, _, _ = comparator.read_rtl(str(path))
            for record in records:
                name = mnemonic_at(record[0], image if label == "production" else
                                   (project / "build/elf" / (path.name[:-len("_epvisco.txt")] + ".bin")).read_bytes(),
                                   table)
                if name and name not in first_records:
                    first_records[name] = {"mnemonic": name, "first_trace": path.name,
                                           "pc": "0x%08x" % record[0], "vd": record[2],
                                           "v31_0": "%08x" % record[6]}
    coverage_rows = []
    for name in table:
        item = first_records.get(name, {})
        coverage_rows.append({
            "mnemonic": name, "default_dynamic": default_seen.get(name, 0),
            "production_dynamic": production_seen.get(name, 0),
            "combined_dynamic": combined[name],
            "recorded": combined[name] > 0,
            "first_trace": item.get("first_trace", ""), "first_pc": item.get("pc", ""),
            "first_vd": item.get("vd", ""), "first_v31_0": item.get("v31_0", ""),
        })
    with (HERE / "coverage.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    relu_rows = production["rows"][0]["vreq4_relu_records"]
    with (HERE / "vreq4_relu_records.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = (list(relu_rows[0]) if relu_rows else
                  ["sequence", "epv_record_index", "pc", "vwr", "vd", "v127_96",
                   "v95_64", "v63_32", "v31_0", "vcfg_written", "vcfg"])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(relu_rows)
    with (HERE / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["configuration", "comparable_programs", "R", "S", "E", "T", "B",
                         "complete", "instructions_seen", "instructions_total", "all_agree"])
        writer.writerow(["default", default["n_comparable"], default["n_agree_reg"],
                         default["n_agree_store"], default["n_agree_epv"],
                         default["n_agree_trap"], default["n_agree_epv_bus"],
                         default["n_complete"], default["epv_instructions_seen"],
                         default["epv_instructions_total"], default["all_agree"]])
        row = production["rows"][0]
        writer.writerow(["production_vreq4_relu", 1,
                         int(row["agree_reg"]), int(row["agree_store"]),
                         int(row["agree_epv"]), int(row["agree_trap"]),
                         int(row["agree_epv_bus"]), int(row["terminated_complete"]),
                         len(production_seen), len(table), production["all_agree"]])
        writer.writerow(["combined", default["n_comparable"] + 1,
                         default["n_agree_reg"] + int(row["agree_reg"]),
                         default["n_agree_store"] + int(row["agree_store"]),
                         default["n_agree_epv"] + int(row["agree_epv"]),
                         default["n_agree_trap"] + int(row["agree_trap"]),
                         default["n_agree_epv_bus"] + int(row["agree_epv_bus"]),
                         default["n_complete"] + int(row["terminated_complete"]),
                         len([name for name, count in combined.items() if count > 0]),
                         len(table), default["all_agree"] and production["all_agree"] and not missing])
    summary = {
        "default": {"comparable": default["n_comparable"],
                    "R": default["n_agree_reg"], "S": default["n_agree_store"],
                    "E": default["n_agree_epv"], "T": default["n_agree_trap"],
                    "B": default["n_agree_epv_bus"], "complete": default["n_complete"],
                    "instructions_seen": default["epv_instructions_seen"],
                    "instructions_total": default["epv_instructions_total"],
                    "all_agree": default["all_agree"]},
        "production": {"comparable": 1,
                       "R": int(row["agree_reg"]), "S": int(row["agree_store"]),
                       "E": int(row["agree_epv"]), "T": int(row["agree_trap"]),
                       "B": int(row["agree_epv_bus"]), "complete": int(row["terminated_complete"]),
                       "instructions_seen": len(production_seen),
                       "instructions_total": len(table),
                       "vreq4_relu_dynamic_rtl": row["vreq4_relu_dynamic_rtl"],
                       "vreq4_relu_dynamic_iss": row["vreq4_relu_dynamic_iss"],
                       "vreq4_relu_vectors_agree": row["vreq4_relu_vectors_agree"],
                       "final_logits_agree": row["final_logits_agree"],
                       "uart_agree": row["uart_agree"], "all_agree": production["all_agree"]},
        "combined": {"instructions_seen": len([name for name, count in combined.items() if count > 0]),
                     "instructions_total": len(table), "missing": missing,
                     "coverage": "20/20" if not missing else "%d/%d" %
                     (len([name for name, count in combined.items() if count > 0]), len(table)),
                     "all_agree": default["all_agree"] and production["all_agree"] and not missing},
        "public_file_changes_required": False,
        "work_directory": str(work),
    }
    return summary


def report_source(configuration, report, execution):
    origin = report.get('execution')
    if origin is None:
        kind = 'packaged_archive'
    else:
        kind = 'current_run' if origin == execution else 'previous_run'
    return {'result_file': f'{configuration}_epv.json', 'origin': kind, 'execution': origin}


def write_run_summary(execution, actual, combined_summary=None):
    path = HERE / 'summary.json'
    if combined_summary is None:
        summary = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        if 'combined' in summary:
            summary.setdefault('combined_run', {'origin': 'packaged_archive'})
    else:
        summary = combined_summary
    summary['run'] = {**execution, 'executed': actual, 'combined_updated': combined_summary is not None}
    write_json(path, summary)
    if combined_summary is None and 'combined' in summary:
        print('COMBINED stored result retained in summary.json; see run for this execution', flush=True)
    print('SUMMARY summary.json run', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "default", "production"), default="all")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--max-steps", type=int, default=20_000_000)
    parser.add_argument("--reuse-production-sim", action="store_true",
                        help="reuse the already built production simulator in --work")
    args = parser.parse_args()
    work = args.work.resolve()
    execution = {'mode': args.mode, 'started_utc': datetime.now(timezone.utc).isoformat(),
                 'work_directory': str(work)}
    actual = {}
    print(f'MODE {args.mode}', flush=True)
    work.mkdir(parents=True, exist_ok=True)
    project = prepare_project(work)
    default_sim = ROOT / "build/sim/epv32sim.exe"
    default = None
    rt = comparator = epv_iss = None
    if args.mode in ("all", "default"):
        if not default_sim.is_file():
            bash = tc_env.find_bash()
            run_command([bash, "02_验证与工具/flow/build_sim.sh"], cwd=ROOT, log=work / "build_default_sim.txt")
        default, rt, comparator = default_run(project, default_sim, execution)
        actual['default'] = {'result_file': 'default_epv.json',
                             'instructions_seen': default['epv_instructions_seen'],
                             'instructions_total': default['epv_instructions_total'],
                             'comparable': default['n_comparable'], 'complete': default['n_complete'],
                             'all_agree': default['all_agree']}
        print("DEFAULT %d/%d instructions, all_agree=%s complete=%d/%d result=default_epv.json" %
              (default["epv_instructions_seen"], default["epv_instructions_total"], default["all_agree"],
               default['n_complete'], default['n_comparable']),
              flush=True)
    if args.mode in ("all", "production"):
        sys.path.insert(0, str(ROOT / "02_验证与工具/tb/golden"))
        import epv_iss
        reused_sim = work / "production_sim/epv32sim_production_vreq4_relu.exe"
        if args.reuse_production_sim and reused_sim.is_file():
            simulator = reused_sim
            build_info = {"reused": True, "sha256": sha256(simulator)}
        else:
            simulator, build_info = build_production_simulator(work, project)
        if rt is None:
            rt, comparator = import_comparator(project, simulator)
        rt.SIM = str(simulator)
        table = comparator.decode_table()
        production, trace = production_compare(work, project, simulator, rt, comparator,
                                               epv_iss, table, args.max_steps, execution)
        row = production["rows"][0]
        actual['production'] = {'result_file': 'production_epv.json',
                                'instructions_seen': len(row['epv_by_mnemonic']), 'instructions_total': len(table),
                                'vreq4_relu_dynamic_rtl': row['vreq4_relu_dynamic_rtl'],
                                'vreq4_relu_dynamic_iss': row['vreq4_relu_dynamic_iss'],
                                'all_agree': production['all_agree']}
        print(('PRODUCTION VREQ4.RELU dynamic=%d/%d vectors_agree=%s final_logits_agree=%s all_agree=%s '
               'instructions=%d/%d result=production_epv.json') %
              (row["vreq4_relu_dynamic_rtl"], row["vreq4_relu_dynamic_iss"],
               row["vreq4_relu_vectors_agree"], row["final_logits_agree"], production["all_agree"],
               actual['production']['instructions_seen'], len(table)),
              flush=True)
        if args.mode == "production":
            prior = HERE / "default_epv.json"
            if prior.is_file():
                default = json.loads(prior.read_text(encoding="utf-8"))
        if default is not None:
            summary = write_reports(default, production, work, project, rt, comparator,
                                    epv_iss, trace)
            sources = {'default': report_source('default', default, execution),
                       'production': report_source('production', production, execution)}
            summary['combined_run'] = {**execution, 'sources': sources}
            print('COMBINED %s all_agree=%s default_origin=%s default_file=%s '
                  'production_origin=%s production_file=%s' % (summary['combined']['coverage'],
                      summary['combined']['all_agree'], sources['default']['origin'],
                      sources['default']['result_file'], sources['production']['origin'],
                      sources['production']['result_file']), flush=True)
            write_run_summary(execution, actual, summary)
            return 0 if summary["combined"]["all_agree"] else 1
        write_run_summary(execution, actual)
        return 0 if production["all_agree"] else 1
    write_run_summary(execution, actual)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
