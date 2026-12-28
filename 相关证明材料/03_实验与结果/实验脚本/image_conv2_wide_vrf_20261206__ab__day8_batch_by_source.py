#!/usr/bin/env python3
"""Per-source breakdown of the Day-8 board batch vs archived acceptance."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
ARCHIVED = ROOT / "03_实验与结果/results/bench/goal_acceptance_20261205/current_default_all.csv"
NEW = Path(__file__).resolve().parents[1] / "board_batch_default.csv"
SOURCES = [("CIFAR-10", 0, 10000), ("CIFAR-10.1", 10000, 12000), ("CIFAR-10.2", 12000, 14000),
           ("STL-10", 14000, 21200), ("COCO", 21200, 21469)]
OUT = ROOT / "03_实验与结果/results/bench/image_conv2_wide_vrf_20261206/board_batch_by_source.csv"


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


old_rows = read(ARCHIVED)
new_rows = read(NEW)
rows = []
for source in SOURCES:
    part = slice(source[1], source[2])
    old_part, new_part = old_rows[part], new_rows[part]
    old_hit = sum(1 for r in old_part if r["final_prediction"] == r["label"])
    new_hit = sum(1 for r in new_part if r["final_prediction"] == r["label"])
    old_cycles = [int(r["image_cycles"]) for r in old_part]
    new_cycles = [int(r["image_cycles"]) for r in new_part]
    rows.append({
        "source": source[0],
        "images": len(new_part),
        "correct_old": old_hit,
        "correct_new": new_hit,
        "identical": old_hit == new_hit,
        "mean_cycles_old": round(mean(old_cycles), 2),
        "mean_cycles_new": round(mean(new_cycles), 2),
        "saved": round(mean(old_cycles) - mean(new_cycles), 2),
        "saved_pct": round(100 * (mean(old_cycles) - mean(new_cycles)) / mean(old_cycles), 2),
        "p95_new": float(np.percentile(new_cycles, 95)),
    })
fields = list(rows[0])
with OUT.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=1, ensure_ascii=False))
