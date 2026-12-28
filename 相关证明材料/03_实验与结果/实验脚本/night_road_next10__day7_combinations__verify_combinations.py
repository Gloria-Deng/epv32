#!/usr/bin/env python3
"""Verify the four locator/classifier combinations against prior days."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY3 = BENCH / "night_road_next10/day3_brightness"
DAY4 = BENCH / "night_road_next10/day4_yolox_finetune"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    frames = read_csv(HERE / "frames.csv")
    targets = read_csv(HERE / "targets.csv")
    paired = read_csv(HERE / "paired_changes.csv")
    known = read_csv(HERE / "known_box_classification.csv")
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    checks = {}
    checks["frame_rows"] = len(frames) == 152 * 4
    checks["target_rows"] = len(targets) == 182 * 4
    checks["known_rows"] = len(known) == 182 * 2
    checks["forward_calls"] = summary["actual_yolox_forward_calls"] == 304
    expected = {
        "oldloc_oldcls": (56, 37, 10), "newloc_oldcls": (97, 40, 5),
        "oldloc_newcls": (56, 37, 30), "newloc_newcls": (97, 40, 20)}
    checks["combo_counts"] = all(
        (summary["combos"][combo]["overall"]["with_suitable_candidate"],
         summary["combos"][combo]["overall"]["selected"],
         summary["combos"][combo]["overall"]["selected_and_correct"]) == values
        for combo, values in expected.items())
    checks["night_counts"] = [summary["combos"][combo]["by_source"]["traffic"]["selected_and_correct"]
                              for combo in expected] == [0, 0, 4, 4]
    checks["mio_counts"] = [summary["combos"][combo]["by_source"]["mio"]["selected_and_correct"]
                            for combo in expected] == [10, 5, 26, 16]
    checks["known_box_counts"] = summary["known_box"]["oldcls"]["overall"]["correct"] == 29 and summary["known_box"]["newcls"]["overall"]["correct"] == 89
    checks["no_combo_adopted"] = not any(item["adopted"] for item in summary["adoption"].values())
    checks["false_trigger_unavailable"] = all(not item["false_trigger_ok"] for item in summary["adoption"].values())
    checks["selected_owner_valid"] = all(
        row["selected_owner"] == row["expected_owner"] and float(row["chosen_iou"]) >= 0.5
        for row in targets if int(row["selected"]))
    checks["selection_unchanged_by_classifier"] = all(
        next(int(item["selected"]) for item in targets if item["combo"] == "oldloc_newcls" and item["target_id"] == row["target_id"]) == int(row["selected"])
        for row in targets if row["combo"] == "oldloc_oldcls") and all(
        next(int(item["selected"]) for item in targets if item["combo"] == "newloc_newcls" and item["target_id"] == row["target_id"]) == int(row["selected"])
        for row in targets if row["combo"] == "newloc_oldcls")
    checks["timing_finite"] = all(np.isfinite(float(row[key])) for row in frames for key in ("repeated_total_ms", "cold_total_ms"))

    old_day3 = {row["target_id"]: row for row in read_csv(DAY3 / "targets.csv") if row["variant"] == "baseline_076"}
    old_day4 = {row["target_id"]: row for row in read_csv(DAY4 / "evaluation/targets.csv")}
    differences = []
    for row in targets:
        if row["combo"] == "oldloc_oldcls":
            old = old_day3[row["target_id"]]
            if int(row["selected"]) != int(old["selected"]) or int(row["selected_and_correct"]) != int(old["selected_and_correct"]):
                differences.append((row["combo"], row["target_id"], "selection"))
            for name in CLASSES:
                if int(row[f"score_{name}"]) != int(old[f"score_{name}"]):
                    differences.append((row["combo"], row["target_id"], name))
        elif row["combo"] == "newloc_oldcls":
            old = old_day4[row["target_id"]]
            if int(row["selected"]) != int(old["selected"]) or int(row["selected_and_correct"]) != int(old["selected_and_correct"]):
                differences.append((row["combo"], row["target_id"], "selection"))
            for name in CLASSES:
                if int(row[f"score_{name}"]) != int(old[f"score_{name}"]):
                    differences.append((row["combo"], row["target_id"], name))
    checks["prior_day_reproduction"] = not differences
    paired_sums = {}
    for row in paired:
        key = (row["first"], row["second"])
        paired_sums.setdefault(key, []).append(row)
    checks["paired_counts"] = all(
        sum(int(row["newly_correct"]) for row in rows) == summary["paired"][f"{first}__{second}"]["newly_correct"]
        and sum(int(row["lost_correct"]) for row in rows) == summary["paired"][f"{first}__{second}"]["lost_correct"]
        for (first, second), rows in paired_sums.items())
    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  prior_day_differences=differences[:20],
                  decision="No combination is adopted. New-classifier combinations fail retained-source and no-vehicle false-trigger criteria.")
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
