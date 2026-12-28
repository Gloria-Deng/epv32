#!/usr/bin/env python3
"""Verify source identity, required members and four-tier firmware rebuilds for the day-12 package."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROGRAMS = ("image.bin", "image10.bin", "resident.bin", "kws.bin", "kws_events.bin")
OVERLAYS = {
    "current12": "image_night12_conv2_bias_reuse_30mhz",
    "legacy12": "image_night12_vrf20_compat_30mhz",
    "current10": "image10_conv1_4x4_30mhz",
    "preceding5x3": "image_night12_conv1_5x3_30mhz",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--unpack", type=Path, required=True)
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT, help="current source tree to compare")
    parser.add_argument("--receipt", type=Path, help="external receipt to verify")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    failures = []
    with ZipFile(args.archive) as archive:
        bad_crc = archive.testzip()
        names = set(archive.namelist())
        forbidden = [name for name in names if "__pycache__" in name or name.endswith((".pyc", ".pyo"))
                     or "/.git/" in name or name.startswith(".git/")]
        source_differences = []
        unpack_differences = []
        compared = 0
        for name in sorted(names - {"README.md", "研发计划.md"}):
            source = args.source / name
            unpacked = args.unpack / name
            if not source.is_file():
                source_differences.append({"member": name, "reason": "missing source"})
            else:
                compared += 1
                if archive.read(name) != source.read_bytes():
                    source_differences.append({"member": name, "reason": "different bytes"})
            if not unpacked.is_file():
                unpack_differences.append({"member": name, "reason": "missing unpacked file"})
            elif archive.read(name) != unpacked.read_bytes():
                unpack_differences.append({"member": name, "reason": "different bytes"})
        required = ["02_验证与工具/tools/road_preparation.py", "02_验证与工具/tools/run_shared_inference.py", "02_验证与工具/tools/road_decision.py",
                    "03_实验与结果/results/bench/night_road_next10/day12_delivery/DECISIONS.md",
                    "03_实验与结果/results/bench/night_road_next10/day12_road_entry/models/yolox_road_car2.onnx",
                    "03_实验与结果/results/bench/night_road_next10/day12_road_entry/reference/newloc_frames.csv",
                    "03_实验与结果/results/bench/night_road_next10/day12_road_entry/compare_combinations.py",
                    "03_实验与结果/results/bench/night_road_next10/day12_delivery/package_inputs.json",
                    "03_实验与结果/results/bench/night_road_next10/day12_delivery/experiment_verification.json",
                    "03_实验与结果/results/bench/night_road_next10/day11_independent_night/images.csv",
                    "03_实验与结果/results/bench/night_road_next10/day11_independent_night/uavdt_sequence_counts.csv",
                    "03_实验与结果/results/bench/night_road_next10/day11_independent_night/summarize_uavdt_counts.py",
                    "03_实验与结果/results/bench/night_road_next10/day11_conv2_weight_buffer/README.md",
                    "03_实验与结果/results/bench/night_road_next10/day11_conv2_8x4_debug/README.md"]
        missing = [name for name in required if name not in names]
        manifest_name = "03_实验与结果/results/bench/night_road_next10/day12_delivery/package_inputs.json"
        manifest_mismatches = []
        manifest_files = 0
        if manifest_name in names:
            manifest = json.loads(archive.read(manifest_name))
            for row in manifest["files"]:
                manifest_files += 1
                member = row["member"]
                if member not in names or digest(archive.read(member)) != row["sha256"]:
                    manifest_mismatches.append(member)
        else:
            manifest_mismatches.append(manifest_name)
        rebuilds = {}
        for config, overlay in OVERLAYS.items():
            rows = []
            for program in PROGRAMS:
                member = f"03_实验与结果/results/pynq_z2/{overlay}/{program}"
                local = args.rebuild / config / "shared" / program
                if not local.is_file():
                    failures.append(f"missing rebuilt file: {local}")
                    continue
                if member not in names:
                    failures.append(f"missing package member: {member}")
                    continue
                rebuilt, packaged = local.read_bytes(), archive.read(member)
                rows.append({"program": program, "member": member, "bytes": len(rebuilt),
                             "rebuilt_sha256": digest(rebuilt), "package_sha256": digest(packaged),
                             "identical": rebuilt == packaged})
                if rebuilt != packaged:
                    failures.append(f"different bytes: {member}")
            rebuilds[config] = rows
        receipt_result = None
        if args.receipt:
            receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
            expected = {"archive_filename": args.archive.name, "archive_bytes": args.archive.stat().st_size,
                        "archive_sha256": digest(args.archive.read_bytes()), "members": len(names)}
            receipt_result = {key: {"expected": value, "recorded": receipt.get(key), "match": receipt.get(key) == value}
                              for key, value in expected.items()}
            if not all(item["match"] for item in receipt_result.values()):
                failures.append("external receipt does not match final archive")
        if manifest_mismatches:
            failures.append("package input manifest does not match archive members")
        if bad_crc or forbidden or source_differences or unpack_differences or missing or failures:
            status = "FAIL"
        else:
            status = "PASS"
        autotile_log = args.rebuild / "autotile.txt"
        autotile_text = autotile_log.read_text(encoding="utf-8", errors="replace") if autotile_log.is_file() else ""
        autotile_passed = "40 passed" in autotile_text
        if not autotile_passed:
            status = "FAIL"
        result = {
            "status": status, "archive": str(args.archive), "archive_bytes": args.archive.stat().st_size,
            "archive_sha256": digest(args.archive.read_bytes()), "members": len(names), "zip_crc_test": "PASS" if bad_crc is None else bad_crc,
            "forbidden_members": forbidden, "source_files_compared": compared,
            "source_differences": source_differences, "unpack_differences": unpack_differences,
            "receipt": receipt_result, "required_missing": missing,
            "input_manifest_files": manifest_files, "input_manifest_mismatches": manifest_mismatches,
            "firmware_rebuilds": rebuilds, "firmware_programs_checked": sum(len(rows) for rows in rebuilds.values()),
            "firmware_all_identical": all(row["identical"] for rows in rebuilds.values() for row in rows),
            "autotile_40_passed": autotile_passed, "failures": failures,
            "notes": ["README.md and 研发计划.md are generated by the packaging script and excluded from source identity comparison.",
                      "No public RTL, AutoTile, resident program or firmware changed; board image/keyword/speech/switch regression is not rerun."],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
