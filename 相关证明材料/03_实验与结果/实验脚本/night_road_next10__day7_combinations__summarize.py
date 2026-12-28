#!/usr/bin/env python3
"""Write flat combination and changed-target tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for combo, item in summary["combos"].items():
        for source in ("all", "mio", "traffic"):
            values = item["overall"] if source == "all" else item["by_source"][source]
            rows.append(dict(combo=combo, source=source, **values,
                             cold_median_ms=item["timing_ms"]["cold_total_ms"]["median"],
                             cold_p95_ms=item["timing_ms"]["cold_total_ms"]["p95"],
                             repeated_median_ms=item["timing_ms"]["repeated_total_ms"]["median"],
                             repeated_p95_ms=item["timing_ms"]["repeated_total_ms"]["p95"],
                             adopted=summary["adoption"][combo]["adopted"]))
    write_csv(HERE / "combination_summary.csv", rows)
    paired = read_csv(HERE / "paired_changes.csv")
    for source in ("traffic", "mio"):
        selected = [row for row in paired if row["source"] == source and row["first"] == "oldloc_oldcls"
                    and row["second"] in {"oldloc_newcls", "newloc_newcls"}]
        write_csv(HERE / f"{source}_changes.csv", selected)
    print(f"Wrote {len(rows)} combination rows")


if __name__ == "__main__":
    main()
