#!/usr/bin/env python3
"""Day 4 analysis: three-result rule (car / truck / hand back) from the head vote.

Threshold selected ONCE on development frames; held-out frames reported at that
threshold.  Two box provenances: the real locator rectangle and the annotated one."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "03_实验与结果/results/bench/image_vehicle_selective_20261206"


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


rows = read(STUDY / "day4_frames.csv")

# Pair each frame: the locator-box row and the annotated row of the primary label.
frames = defaultdict(dict)
for row in rows:
    if row["variant"] == "locator_box":
        frames[(row["source"], row["split"], row["photo"])]["locator"] = row
    elif row["primary"] == "1":
        frames[(row["source"], row["split"], row["photo"])].setdefault("annotated", row)

dev = [(k, v) for k, v in frames.items() if k[1] == "dev"]
held = [(k, v) for k, v in frames.items() if k[1] != "dev"]


def rule(row, T):
    """Hand back when the vehicle-vs-background score gap is small; the head vote
    only picks car versus truck."""
    car, truck = int(row["car_score"]), int(row["truck_score"])
    vehicle_margin = max(car, truck) - int(row["background_max"])
    if vehicle_margin < T or (row["variant"] == "locator_box" and not int(row["locator_found"])):
        return 0
    return 9 if int(row["vote"]) > 0 else 1


def evaluate(pairs, provenance, T):
    stats = defaultdict(int)
    for key, v in pairs:
        row = v[provenance]
        label = int(row["label"])
        verdict = rule(row, T)
        if verdict == 0:
            stats["handed_back"] += 1
            stats["generic_correct"] += int(int(row["generic_pred"]) == label)
            if label == 9:
                stats["trucks_returned"] += 1
            if int(row["detections"]) == 0:
                stats["empty_frames_returned"] += 1
        else:
            stats["auto_handled"] += 1
            stats["auto_correct"] += int(verdict == label)
            if int(row["detections"]) == 0:
                stats["empty_frames_misreported"] += 1
                stats["empty_frames_auto"] += 1
    stats["frames"] = len(pairs)
    return stats


def sweep(pairs, provenance, thresholds):
    table = []
    for T in thresholds:
        s = evaluate(pairs, provenance, T)
        covered = s["auto_handled"]
        table.append({
            "T": T, "coverage": covered / len(pairs),
            "covered_correct": s["auto_correct"],
            "auto_accuracy_pct": round(100 * s["auto_correct"] / covered, 2) if covered else None,
            "total_correct": s["auto_correct"] + s["generic_correct"],
            "empty_misreported": s["empty_frames_misreported"],
            "trucks_returned": s["trucks_returned"],
        })
    return table


thresholds = list(range(0, 301, 10))
dev_table_locator = sweep(dev, "locator", thresholds)
dev_table_annotated = sweep(dev, "annotated", thresholds)
best = max(dev_table_locator, key=lambda row: row["total_correct"])
T = best["T"]
held_table_locator = sweep(held, "locator", [T])
held_table_annotated = sweep(held, "annotated", [T])

report = {
    "rule": "Use the vehicle head on an accepted crop with vehicle margin >= T, otherwise return the ordinary 10x10 balanced prediction on the photo.",
    "threshold_selected_on": "development frames using the automatic aerial crop",
    "chosen_T": T,
    "dev_sweep_annotated": dev_table_annotated,
    "dev_sweep_locator": dev_table_locator,
    "dev_at_T_annotated": evaluate(dev, "annotated", T),
    "held_at_T_annotated": evaluate(held, "annotated", T),
    "dev_at_T_locator": evaluate(dev, "locator", T),
    "held_at_T_locator": evaluate(held, "locator", T),
    "held_by_source": {source: evaluate([(key, pair) for key, pair in held if key[0] == source], "locator", T)
                       for source in sorted({key[0] for key, _ in held})},
    "note": "One primary target per frame. Generic scores use the actual 10x10 image entry, quadrant head and mirror at margin <= 10.",
}
(STUDY / "day4_rule_analysis.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: report[k] for k in ("chosen_T", "dev_at_T_locator", "held_at_T_locator",
                                          "dev_at_T_annotated", "held_at_T_annotated")}, indent=1, ensure_ascii=False))
