#!/usr/bin/env python3
"""Build the day-14 research archive and write its external receipt after closing it."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import package_resident_project


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".zip":
        parser.error("output must be a .zip file")
    manifest_path = HERE / "package_inputs.json"
    files = [path for path in package_resident_project.project_files() if path != manifest_path]
    manifest = {
        "purpose": "Source hashes recorded before closing the day-14 archive; final archive hash is in the external receipt.",
        "files": [{"member": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                   "sha256": sha256(path)} for path in files],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    package_resident_project.package(output)
    with ZipFile(output) as archive:
        bad_crc = archive.testzip()
        members = len(archive.namelist())
    if bad_crc is not None:
        raise SystemExit(f"archive CRC failed: {bad_crc}")
    receipt = {
        "archive_filename": output.name,
        "archive_bytes": output.stat().st_size,
        "archive_sha256": sha256(output),
        "members": members,
        "zip_crc_test": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_manifest": "03_实验与结果/results/bench/night_road_next10/day14_delivery/package_inputs.json",
        "receipt_location": "external; written after archive close",
    }
    receipt_path = output.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
