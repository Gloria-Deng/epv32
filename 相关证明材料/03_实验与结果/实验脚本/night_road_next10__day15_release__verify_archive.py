#!/usr/bin/env python3
"""Verify day-15 archive identity, manifest, receipt and required result files."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MANIFEST = "03_实验与结果/results/bench/night_road_next10/day15_release/package_inputs.json"
SUMMARIES = (
    "03_实验与结果/results/bench/night_road_next10/day15_release/verification.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/board_validation_summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/scoring/validation_summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/joint_measurement/results/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/joint_measurement/normal_entry_validation.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/board_validation/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/timing/results/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/verification.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences/review_summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences_extra/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/night_frozen_evaluation/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/summary.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/output_validation.json",
    "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/board_output_validation.json",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--unpack", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    failures = []
    with ZipFile(args.archive) as archive:
        bad_crc = archive.testzip()
        names = set(archive.namelist())
        forbidden = [name for name in names if "__pycache__" in name
                     or name.endswith((".pyc", ".pyo", ".gch", ".o", ".obj", ".a", ".d"))
                     or "/obj/" in name
                     or "/.git/" in name or name.startswith(".git/")
                     or "/day15_release/bitstream_rebuild/work/" in name
                     or "/day15_release/bitstream_rebuild/board_validation/overlays/" in name]
        source_differences, unpack_differences = [], []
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
        missing = [name for name in SUMMARIES if name not in names]
        manifest_mismatches, manifest_files = [], 0
        if MANIFEST not in names:
            manifest_mismatches.append(MANIFEST)
        else:
            manifest = json.loads(archive.read(MANIFEST))
            for row in manifest["files"]:
                manifest_files += 1
                member = row["member"]
                if member not in names or digest(archive.read(member)) != row["sha256"]:
                    manifest_mismatches.append(member)
        result_summaries = {}
        for member in SUMMARIES:
            if member not in names:
                continue
            value = json.loads(archive.read(member))
            passed = value.get("all_passed") is True or value.get("all_checks_passed") is True or value.get("ok") is True
            result_summaries[member] = passed
            if not passed:
                failures.append(f"result summary did not pass: {member}")
        receipt_result = None
        if args.receipt:
            receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
            expected = {"archive_filename": args.archive.name, "archive_bytes": args.archive.stat().st_size,
                        "archive_sha256": digest(args.archive.read_bytes()), "members": len(names)}
            receipt_result = {key: {"expected": value, "recorded": receipt.get(key), "match": receipt.get(key) == value}
                              for key, value in expected.items()}
            if not all(item["match"] for item in receipt_result.values()):
                failures.append("external receipt does not match final archive")
        if bad_crc or forbidden or source_differences or unpack_differences or missing or manifest_mismatches:
            failures.append("archive identity, manifest or required-member check failed")
        result = {
            "status": "PASS" if not failures else "FAIL", "archive": str(args.archive),
            "archive_bytes": args.archive.stat().st_size, "archive_sha256": digest(args.archive.read_bytes()),
            "members": len(names), "zip_crc_test": "PASS" if bad_crc is None else bad_crc,
            "source_files_compared": compared, "source_differences": source_differences,
            "unpack_differences": unpack_differences, "forbidden_members": forbidden,
            "required_missing": missing, "input_manifest_files": manifest_files,
            "input_manifest_mismatches": manifest_mismatches, "receipt": receipt_result,
            "result_summaries": result_summaries, "failures": failures,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
