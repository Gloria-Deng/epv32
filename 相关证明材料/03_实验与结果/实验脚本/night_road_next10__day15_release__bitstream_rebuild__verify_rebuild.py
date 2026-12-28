#!/usr/bin/env python3
"""Verify rebuilt source copies, timing, utilization, bitstreams and simulation reports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
TARGETS = ("resident", "independent", "current10_resident")
UNCHANGED_RTL = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
                 "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_wbuf36.v")
BASE_FILES = ("build_overlay.tcl", "epv32_pynq.xdc", "run_epv32.py", "source_base.json")
LEGACY_EXPERIMENT_ROOTS = (
    "E:/codexproject/epv32_day8_night12_base/image12",
    "E:/codexproject/epv32_enhanced_rebuild_20261207",
    "E:/codexproject/day14_current10",
    "E:/codexproject/day14_resident_weight_buffer",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def firmware_from_mem(folder):
    image = bytearray()
    for name in ("firmware_lo.mem", "firmware_hi.mem"):
        for line in (folder / name).read_text(encoding="ascii").splitlines():
            if line.strip():
                image.extend(int(line, 16).to_bytes(4, "little"))
    return bytes(image)


def physical_path(path, output_root, target):
    """Resolve a live short mapping, or the matching work directory after cleanup."""
    mapping = subprocess.check_output(["subst"], text=True, encoding="gb18030", errors="replace")
    for line in mapping.splitlines():
        match = re.match(r"([A-Za-z]:\\:)\s*=>\s*(.*)", line.strip())
        if match and Path(match.group(2)).resolve() == output_root:
            root = match.group(1)[:2] + "\\"
            if str(path).upper().startswith(root.upper()):
                return output_root / Path(path).relative_to(root)
    suffix = Path("work") / f"vivado_{target}"
    parts = Path(path).parts
    for index in range(len(parts) - len(suffix.parts) + 1):
        if tuple(part.lower() for part in parts[index:index + len(suffix.parts)]) == tuple(
                part.lower() for part in suffix.parts):
            return output_root / suffix
    return path


def prepared_copies(manifest, output_root):
    prepared_root = output_root / "prepared"
    copies = {}
    for item in manifest["copies"]:
        relative = Path(item["prepared"]["absolute_path"]).relative_to(prepared_root)
        copies[relative.as_posix()] = item
    return copies


def transformed_rtl_matches(work, prepared, summary):
    definitions = (prepared / "01_设计源码/rtl/epv32_defs.vh").read_text(encoding="utf-8")
    actual_definitions = (work / "src/epv32_defs.vh").read_text(encoding="utf-8")
    if actual_definitions != "`define EPV_ENABLE_VREQ4_RELU\n`define EPV_WBUF36_ENABLE\n" + definitions:
        return False
    top = (prepared / "01_设计源码/rtl/board/epv32_pynq_top.v").read_text(encoding="utf-8")
    for index, item in enumerate(summary["ranges"]):
        for suffix, key in (("BASE", "base"), ("END", "end_exclusive")):
            old = f"parameter [31:0] WBUF{index}_{suffix} = 32'd0"
            if top.count(old) != 1:
                return False
            top = top.replace(old, f"parameter [31:0] WBUF{index}_{suffix} = 32'd{int(item[key], 0)}")
    return (work / "src/epv32_pynq_top.v").read_text(encoding="utf-8") == top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=HERE)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    manifest = json.loads((output_root / "prepared/copy_manifest.json").read_text(encoding="utf-8"))
    copies = prepared_copies(manifest, output_root)
    selected_sources = [item["original"] for item in manifest["copies"]]
    legacy_inputs = []
    for item in selected_sources:
        normalized = item["absolute_path"].replace("\\", "/").lower()
        for legacy_root in LEGACY_EXPERIMENT_ROOTS:
            if normalized == legacy_root.lower() or normalized.startswith(legacy_root.lower() + "/"):
                legacy_inputs.append({"path": item["absolute_path"], "legacy_root": legacy_root})
                break
    checks = {
        "all_prepared_hashes_match": all(
            item["hash_matches"] and Path(item["prepared"]["absolute_path"]).is_file()
            and sha(Path(item["prepared"]["absolute_path"])) == item["original"]["sha256"]
            for item in manifest["copies"]),
        "all_selected_sources_match_manifest": all(
            Path(item["absolute_path"]).is_file() and sha(Path(item["absolute_path"])) == item["sha256"]
            for item in selected_sources),
        "no_legacy_experiment_input": not legacy_inputs,
    }
    targets = {}
    rows = []
    for target in TARGETS:
        summary_path = output_root / f"build_{target}.json"
        if not summary_path.is_file():
            targets[target] = {"status": "not_built"}
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        work = physical_path(Path(summary["work"]), output_root, target)
        firmware_name = "current10" if target == "current10_resident" else "current12"
        prepared_firmware = output_root / f"prepared/firmware/{firmware_name}/shared/resident.bin"
        bit = output_root / "bitstream" / target / "epv32_pynq.bit"
        checks[f"{target}_base_files_match"] = all(
            sha(work / name) == sha(output_root / "prepared/source_base" / name) for name in BASE_FILES)
        checks[f"{target}_production_rtl_matches"] = all(
            sha(work / "src" / name) == copies[f"01_设计源码/rtl/{name}"]["original"]["sha256"] for name in UNCHANGED_RTL)
        checks[f"{target}_transformed_rtl_matches"] = transformed_rtl_matches(work, output_root / "prepared", summary)
        checks[f"{target}_board_files_match"] = all(
            sha(output_root / "prepared" / relative) == item["original"]["sha256"]
            for relative, item in copies.items() if relative.startswith("board_files/"))
        checks[f"{target}_firmware_mem_matches"] = firmware_from_mem(work / "src") == prepared_firmware.read_bytes().ljust(48 * 1024, b"\0")
        checks[f"{target}_bit_hash_matches"] = sha(bit) == summary["bit_sha256"]
        checks[f"{target}_firmware_hash_matches"] = sha(prepared_firmware) == summary["resident_sha256"]
        timing = (work / "timing_summary_routed.rpt").read_text(encoding="utf-8", errors="replace")
        checks[f"{target}_clock_constraint_33ns"] = bool(re.search(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+33\.000", timing))
        checks[f"{target}_timing_met"] = summary["wns_ns"] >= 0 and summary["whs_ns"] >= 0
        targets[target] = {**summary, "status": "built", "work": str(work)}
        rows.append({"target": target, "wns_ns": summary["wns_ns"], "whs_ns": summary["whs_ns"],
                     "lut": summary["slice_luts"], "ff": summary["slice_registers"],
                     "lutram": summary["lut_as_distributed_ram"], "bram": summary["block_ram_tiles"],
                     "dsp": summary["dsp_slices"], "bit_sha256": summary["bit_sha256"]})
    simulations = {}
    for tier in ("current12", "current10"):
        path = output_root / f"simulation_{tier}.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            simulations[tier] = {"all_passed": report["all_passed"], "checks": report["checks"],
                                 "report": str(path)}
            checks[f"{tier}_simulation_passed"] = report["all_passed"]
        else:
            simulations[tier] = {"status": "not_run"}
    report = {"all_checks_passed": all(checks.values()), "checks": checks,
              "targets": targets, "simulations": simulations, "output_root": str(output_root),
              "legacy_experiment_inputs": legacy_inputs,
              "source_checks": {"selected_source_files": len(selected_sources),
                                "selected_production_rtl": [item["absolute_path"] for item in manifest["sources"]
                                                             if item["role"] == "production_rtl"],
                                "selected_board_files_root": str(output_root / "prepared/board_files"),
                                "selected_firmware": [str(output_root / "prepared/firmware" / tier / "shared")
                                                      for tier in ("current12", "current10")],
                                "selected_source_project": manifest["base_effective"]["absolute_path"]},
              "base_proof": {"source": manifest["base_effective"],
                             "actual_work_files": {target: {name: sha(Path(targets[target]["work"]) / name)
                                                             for name in BASE_FILES}
                                                   for target in TARGETS if targets[target]["status"] == "built"}}}
    (output_root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_root / "resource_timing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("target", "wns_ns", "whs_ns", "lut", "ff", "lutram", "bram", "dsp", "bit_sha256"))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 第15天三档位流重建核对", "", "| 位流 | WNS ns | WHS ns | LUT | FF | LUTRAM | BRAM | DSP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"resident": "current12 常驻", "independent": "current12 独立", "current10_resident": "current10 常驻"}
    for row in rows:
        lines.append(f"| {labels[row['target']]} | {row['wns_ns']:+.3f} | {row['whs_ns']:+.3f} | {row['lut']} | {row['ff']} | {row['lutram']} | {row['bram']} | {row['dsp']} |")
    lines.extend(["", f"全部核对通过：{report['all_checks_passed']}", "",
                   "源路径、复制目标和 SHA-256 见 prepared/copy_manifest.json；实际工作目录源基础文件哈希见 verification.json。"])
    (output_root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_passed": report["all_checks_passed"], "failed_checks":
                      [name for name, value in checks.items() if not value]}, ensure_ascii=False, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
