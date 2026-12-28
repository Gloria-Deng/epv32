#!/usr/bin/env python3
"""Compare the Day-8 widened-kernel board batch against the archived acceptance run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
ARCHIVED = ROOT / "03_实验与结果/results/bench/goal_acceptance_20261205/current_default_all.csv"
NEW = Path(__file__).resolve().parents[1] / "board_batch_default.csv"
OUT = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/board_batch_compare.txt"

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SCORES = tuple(f"{stage}_{name}" for stage in ("original", "flip", "final") for name in CLASSES)
IDENTICAL = ("index", "image_id", "inference_count", "label", "margin", "flipped", "original_prediction", "final_prediction", *SCORES)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def column(rows, name):
    return [int(row[name]) for row in rows]


def main(reference=ARCHIVED, candidate=NEW, output=OUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=reference)
    parser.add_argument("--candidate", type=Path, default=candidate)
    parser.add_argument("--out", type=Path, default=output)
    args = parser.parse_args()
    old_rows = read(args.reference)
    new_rows = read(args.candidate)
    if len(old_rows) != len(new_rows):
        raise SystemExit(f"Different image counts: {len(old_rows)} and {len(new_rows)}")

    mismatch = 0
    first = None
    for index, (a, b) in enumerate(zip(old_rows, new_rows, strict=True)):
        for name in IDENTICAL:
            if a[name] != b[name]:
                mismatch += 1
                if first is None:
                    first = (index, name, a[name], b[name])

    old_cycles = column(old_rows, "image_cycles")
    new_cycles = column(new_rows, "image_cycles")
    summary = {
        "rows": len(new_rows),
        "score_and_decision_columns": len(IDENTICAL),
        "mismatches": mismatch,
        "first_mismatch": first,
        "accuracy_old": sum(1 for r in old_rows if r["final_prediction"] == r["label"]),
        "accuracy_new": sum(1 for r in new_rows if r["final_prediction"] == r["label"]),
        "mean_image_cycles_old": round(mean(old_cycles), 2),
        "mean_image_cycles_new": round(mean(new_cycles), 2),
        "p95_image_cycles_old": float(np.percentile(old_cycles, 95)),
        "p95_image_cycles_new": float(np.percentile(new_cycles, 95)),
        "mean_conv2_old": round(mean(column(old_rows, "conv2_cycles")), 2),
        "mean_conv2_new": round(mean(column(new_rows, "conv2_cycles")), 2),
        "mirror_rows_old": sum(1 for r in old_rows if int(r["inference_count"]) == 2),
        "mirror_rows_new": sum(1 for r in new_rows if int(r["inference_count"]) == 2),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    args.out.write_text(text + "\n", encoding="utf-8")
    return int(mismatch != 0)


if __name__ == "__main__":
    raise SystemExit(main())
