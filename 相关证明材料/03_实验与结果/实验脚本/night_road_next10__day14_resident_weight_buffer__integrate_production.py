#!/usr/bin/env python3
"""Copy accepted candidate RTL into production without publishing bitstreams."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILES = ("epv32_core.v", "epv32_epv.v", "board/epv32_pynq_top.v", "epv32_wbuf36.v")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    if not summary["all_passed"]:
        raise SystemExit("Summary has failed checks; production RTL remains unchanged")
    records = []
    for name in FILES:
        source = HERE / "rtl" / name
        destination = ROOT / "rtl" / name
        records.append({"file": f"01_设计源码/rtl/{name}", "candidate_sha256": sha(source),
                        "production_before_sha256": sha(destination) if destination.exists() else None})
        if args.apply:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            records[-1]["production_after_sha256"] = sha(destination)
    result = {"applied": args.apply, "files": records}
    (HERE / "production_integration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
