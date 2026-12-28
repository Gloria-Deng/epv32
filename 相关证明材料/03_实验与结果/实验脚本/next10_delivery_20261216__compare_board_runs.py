#!/usr/bin/env python3
"""Compare two next10 board CSV files and report decisions, cycles and regressions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SCORES = tuple(f"{stage}_{name}" for stage in ("original", "flip", "final") for name in CLASSES)
IDENTICAL = ("index", "image_id", "inference_count", "label", "margin", "flipped",
             "original_prediction", "final_prediction", *SCORES)
CYCLE_COLUMNS = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "image_cycles")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def cycle_summary(rows: list[dict[str, str]], name: str) -> dict:
    result = {"rows": len(rows)}
    for column in CYCLE_COLUMNS:
        values = np.asarray([int(row[column]) for row in rows], dtype=np.int64)
        result[name + "_" + column] = {
            "mean": round(float(values.mean()), 6),
            "p95": float(np.percentile(values, 95)),
            "min": int(values.min()),
            "max": int(values.max()),
        }
    result[name + "_correct"] = sum(int(row["final_prediction"]) == int(row["label"]) for row in rows)
    result[name + "_mirror_rows"] = sum(int(row["inference_count"]) == 2 for row in rows)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old_rows, new_rows = read(args.reference), read(args.candidate)
    if len(old_rows) != len(new_rows):
        raise SystemExit(f"row count differs: {len(old_rows)} vs {len(new_rows)}")
    mismatches = []
    for index, (old, new) in enumerate(zip(old_rows, new_rows, strict=True)):
        for name in IDENTICAL:
            if old[name] != new[name]:
                mismatches.append({"row": index, "column": name, "reference": old[name], "candidate": new[name]})
                if len(mismatches) >= 100:
                    break
        if len(mismatches) >= 100:
            break
    cycle_changes = {}
    regressions = {}
    for column in CYCLE_COLUMNS:
        old_values = np.asarray([int(row[column]) for row in old_rows], dtype=np.int64)
        new_values = np.asarray([int(row[column]) for row in new_rows], dtype=np.int64)
        delta = new_values - old_values
        cycle_changes[column] = {
            "mean_delta": round(float(delta.mean()), 6),
            "mean_percent": round(float(delta.mean() / old_values.mean() * 100), 6),
            "p95_delta": round(float(np.percentile(new_values, 95) - np.percentile(old_values, 95)), 6),
            "rows_improved": int((delta < 0).sum()),
            "rows_equal": int((delta == 0).sum()),
            "rows_regressed": int((delta > 0).sum()),
            "max_row_regression": int(delta.max()),
        }
        regressions[column] = [int(i) for i in np.flatnonzero(delta > 0)[:100]]
    report = {
        "reference_file": str(args.reference),
        "candidate_file": str(args.candidate),
        "rows": len(new_rows),
        "identical_columns": len(IDENTICAL),
        "mismatch_count": len(mismatches),
        "first_mismatches": mismatches,
        "reference": cycle_summary(old_rows, "reference"),
        "candidate": cycle_summary(new_rows, "candidate"),
        "cycle_changes": cycle_changes,
        "first_regression_rows": regressions,
        "all_38_identical": not mismatches,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
