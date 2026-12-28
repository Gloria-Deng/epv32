#!/usr/bin/env python3
"""Day 6: same-image four-way comparison of the default and mixed mirror configs,
then a first-pass-informed selector over {default mirror, mixed mirror, no mirror}
under the same mirror budget.  Offline simulation on archived per-image board CSVs."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "03_实验与结果/results/bench/goal_acceptance_20261205/current_default_all.csv"
MIXED = ROOT / "03_实验与结果/results/bench/goal_acceptance_20261205/mixed_source_all.csv"
STUDY = ROOT / "03_实验与结果/results/bench/image_day6_mirror_selection_20261206"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SOURCES = [("CIFAR-10", 0, 10000), ("CIFAR-10.1", 10000, 12000), ("CIFAR-10.2", 12000, 14000),
           ("STL-10", 14000, 21200), ("COCO", 21200, 21469)]


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def label(row):
    return int(row["label"])


def final_hit(row):
    return int(row["final_prediction"]) == label(row)


def first_hit(row):
    return int(row["original_prediction"]) == label(row)


def main() -> None:
    default = read(DEFAULT)
    mixed = read(MIXED)
    assert len(default) == len(mixed) == 21469

    # first-pass scores must be identical between the two runs (shared first pass)
    first_diff = sum(1 for a, b in zip(default, mixed, strict=True)
                     for c in (f"original_{n}" for n in CLASSES) if a[c] != b[c])

    four_way = defaultdict(int)
    for a, b in zip(default, mixed, strict=True):
        da, db = final_hit(a), final_hit(b)
        four_way["both_correct" if da and db else
                 "only_default" if da else
                 "only_mixed" if db else "both_wrong"] += 1

    per_source = []
    for name, lo, hi in SOURCES:
        part = slice(lo, hi)
        counts = defaultdict(int)
        for a, b in zip(default[part], mixed[part], strict=True):
            da, db = final_hit(a), final_hit(b)
            counts["both_correct" if da and db else
                   "only_default" if da else
                   "only_mixed" if db else "both_wrong"] += 1
        per_source.append({
            "source": name, "images": hi - lo,
            "default_correct": sum(final_hit(r) for r in default[part]),
            "mixed_correct": sum(final_hit(r) for r in mixed[part]),
            **counts,
        })

    # ---- selector over {default mirror, mixed mirror, no mirror} ----
    # Choose thresholds on even rows and evaluate on odd rows using the first-pass score gap.
    labels = np.asarray([label(r) for r in default])
    first_pred = np.asarray([int(r["original_prediction"]) for r in default])
    first_scores = np.asarray([[int(r[f"original_{c}"]) for c in CLASSES] for r in default])
    # runner-up margin: best score minus best score among non-predicted classes
    masked = first_scores.copy()
    masked[np.arange(len(first_scores)), first_pred] = -10 ** 6
    runner_up = masked.max(1)
    gap = first_scores[np.arange(len(first_scores)), first_pred] - runner_up
    default_flip = np.asarray([int(r["flipped"]) for r in default])
    mixed_flip = np.asarray([int(r["flipped"]) for r in mixed])
    default_final = np.asarray([int(r["final_prediction"]) for r in default])
    mixed_final = np.asarray([int(r["final_prediction"]) for r in mixed])
    if not np.array_equal(default_flip, mixed_flip):
        raise ValueError("The two archives used different mirror decisions.")

    dev_mask = np.arange(len(default)) % 2 == 0
    held_mask = ~dev_mask

    def apply(rows_mask, lo_t, hi_t):
        # A second inference exists in the archives only where the firmware requested it.
        mirror = rows_mask & default_flip.astype(bool) & (gap >= lo_t)
        final = np.where(mirror, np.where(gap >= hi_t, default_final, mixed_final), first_pred)
        return final, int(mirror.sum()), int(default_flip[rows_mask].sum())

    def score(final, rows_mask):
        return int((final[rows_mask] == labels[rows_mask]).sum())

    # threshold grid selected on dev rows only, subject to the default mirror budget
    grid_lo = list(range(0, 13, 2))
    grid_hi = list(range(0, 15, 2))
    best = None
    protected_best = None
    indices = np.arange(len(labels))
    protected_groups = []
    for _, lo, hi in SOURCES:
        source = (indices >= lo) & (indices < hi) & dev_mask
        protected_groups.extend([source, *(source & (labels == c) for c in (1, 3, 5))])
    for lo_t in grid_lo:
        for hi_t in grid_hi:
            if hi_t < lo_t:
                continue
            final, two_pass, limit = apply(dev_mask, lo_t, hi_t)
            if two_pass > limit:
                continue
            acc = score(final, dev_mask)
            choice = {"lo": lo_t, "hi": hi_t, "dev_correct": acc,
                      "dev_two_pass": two_pass, "dev_budget": limit}
            if best is None or (acc, -two_pass) > (best["dev_correct"], -best["dev_two_pass"]):
                best = choice
            if all(score(final, group) >= score(default_final, group) for group in protected_groups):
                if protected_best is None or (acc, -two_pass) > (protected_best["dev_correct"], -protected_best["dev_two_pass"]):
                    protected_best = choice
    final_held, two_pass_held, limit_held = apply(held_mask, best["lo"], best["hi"])
    protected_held, protected_two_pass, _ = apply(held_mask, protected_best["lo"], protected_best["hi"])
    held_cifar102 = held_mask & (indices >= 12000) & (indices < 14000)
    held_result = {
        "held_correct": score(final_held, held_mask),
        "default_held_correct": int((default_final[held_mask] == labels[held_mask]).sum()),
        "mixed_held_correct": int((mixed_final[held_mask] == labels[held_mask]).sum()),
        "held_two_pass": two_pass_held,
        "held_budget": limit_held,
    }
    # per-class car/cat/dog check on held rows
    class_check = {}
    for cname, cidx in (("automobile", 1), ("cat", 3), ("dog", 5)):
        sel = held_mask & (labels == cidx)
        class_check[cname] = {
            "default_correct": int((default_final[sel] == labels[sel]).sum()),
            "mixed_correct": int((mixed_final[sel] == labels[sel]).sum()),
            "selector_correct": int((final_held[sel] == labels[sel]).sum()),
            "total": int(sel.sum()),
        }

    # oracle: pick the better final prediction per image (needs both mirror runs;
    # quantifies the maximum any first-pass-informed selector could recover)
    oracle_held = int(((default_final[held_mask] == labels[held_mask]) |
                       (mixed_final[held_mask] == labels[held_mask])).sum())
    oracle_gain = oracle_held - int((default_final[held_mask] == labels[held_mask]).sum())

    official_four = defaultdict(int)
    for a, b in zip(default[:10000], mixed[:10000], strict=True):
        da, db = final_hit(a), final_hit(b)
        official_four["both_correct" if da and db else
                      "only_default" if da else
                      "only_mixed" if db else "both_wrong"] += 1

    report = {
        "first_pass_score_differences": first_diff,
        "four_way_total": dict(four_way),
        "official_10000_four_way": dict(official_four),
        "official_10000_default": sum(final_hit(r) for r in default[:10000]),
        "official_10000_mixed": sum(final_hit(r) for r in mixed[:10000]),
        "per_source": per_source,
        "oracle_held_upper_bound": {"held_correct": oracle_held, "gain_vs_default": oracle_gain},
        "selector": {
            "rule": "Among firmware-eligible images: gap >= hi uses default mirror, lo <= gap < hi uses mixed mirror, gap < lo uses only the first pass.",
            "signals": "top-two score gap on the first pass",
            "dev_selected": best,
            "held": held_result,
            "protected_dev_selected": protected_best,
            "protected_held_correct": score(protected_held, held_mask),
            "protected_held_two_pass": protected_two_pass,
            "cifar102_check": {
                "default": sum(final_hit(r) for r in default[12000:14000]),
                "mixed": sum(final_hit(r) for r in mixed[12000:14000]),
                "selector_held_part": score(final_held, held_cifar102),
                "protected_held_part": score(protected_held, held_cifar102),
                "default_held_part": score(default_final, held_cifar102),
                "held_images": int(held_cifar102.sum()),
                "target": 984,
            },
            "car_cat_dog_held": class_check,
        },
    }
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / "day6_analysis.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["selector"], indent=1, ensure_ascii=False))
    print("four-way:", dict(four_way))


if __name__ == "__main__":
    main()
