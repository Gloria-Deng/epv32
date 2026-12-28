#!/usr/bin/env python3
"""Verify the ten shared programs in two rebuilt configurations against a delivery ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

PROGRAMS = ("image.bin", "image10.bin", "resident.bin", "kws.bin", "kws_events.bin")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--build10", type=Path, required=True)
    parser.add_argument("--build12", type=Path, required=True)
    parser.add_argument("--overlay10", required=True)
    parser.add_argument("--overlay12", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    failures = []
    with ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        for config, build, overlay in (("10x10", args.build10, args.overlay10),
                                       ("12x12", args.build12, args.overlay12)):
            for program in PROGRAMS:
                local = build / "shared" / program
                member = f"03_实验与结果/results/pynq_z2/{overlay}/{program}"
                if not local.is_file():
                    failures.append(f"missing rebuilt file: {local}")
                    continue
                if member not in names:
                    failures.append(f"missing package member: {member}")
                    continue
                packaged = archive.read(member)
                rebuilt = local.read_bytes()
                equal = rebuilt == packaged
                rows.append({"configuration": config, "program": program, "member": member,
                             "bytes": len(rebuilt), "rebuilt_sha256": digest(rebuilt),
                             "package_sha256": digest(packaged), "identical": equal})
                if not equal:
                    failures.append(f"different bytes: {member}")
    report = {"archive": str(args.archive), "programs_checked": len(rows), "failures": failures,
              "all_ten_identical": len(rows) == 10 and not failures, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(not report["all_ten_identical"])


if __name__ == "__main__":
    raise SystemExit(main())
