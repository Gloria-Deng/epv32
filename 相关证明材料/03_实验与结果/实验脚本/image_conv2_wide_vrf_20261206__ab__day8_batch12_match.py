#!/usr/bin/env python3
"""Match the Day-8 night12 board batch against each archived 23,645-row run."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[4]
NEW = Path(__file__).resolve().parents[1] / "board_batch_night12.csv"
FILES = [
    ("diverse_baseline", ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/board_baseline_all.csv"),
    ("car_frozen_baseline", ROOT / "03_实验与结果/results/bench/image_car_frozen_20261205/board_baseline_all.csv"),
    ("constrained_baseline", ROOT / "03_实验与结果/results/bench/image_constrained_holdout_20261205/board_baseline_all.csv"),
    ("sources_baseline", ROOT / "03_实验与结果/results/bench/image_truck_sources_20261205/board_baseline_all.csv"),
]
score_cols = [f"{s}_{c}" for s in ("original", "flip", "final")
              for c in ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")]
key_cols = ["index", "label", "margin", "flipped", "original_prediction", "final_prediction"] + score_cols


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


new = read(NEW)
new_hit = sum(1 for r in new if r["final_prediction"] == r["label"])
new_mean = mean(int(r["image_cycles"]) for r in new)
for name, path in FILES:
    old = read(path)
    if len(old) != len(new):
        print(name, "row count", len(old))
        continue
    diff = sum(1 for a, b in zip(old, new, strict=True) for c in key_cols if a[c] != b[c])
    hit = sum(1 for r in old if r["final_prediction"] == r["label"])
    old_mean = mean(int(r["image_cycles"]) for r in old)
    print(f"{name}: archived_correct={hit} new_correct={new_hit} score_diffs={diff} "
          f"mean_cycles {old_mean:.2f} -> {new_mean:.2f} conv2 {old[0]['conv2_cycles']}->{new[0]['conv2_cycles']}")
