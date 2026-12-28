#!/usr/bin/env python3
"""Check the day-12 classifier deliverables against their source counts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    night = read_csv("night_targets.csv")
    train = read_csv("train_selected_crops.csv")
    frames = read_csv("dev_frames.csv")
    metrics = read_csv("dev_method_metrics.csv")
    checks = {
        "night_targets_74": len(night) == 74,
        "night_suitable_52": sum(int(row["with_suitable_candidate"]) for row in night) == 52,
        "night_selected_20": sum(int(row["selected"]) for row in night) == 20,
        "night_correct_2": sum(int(row["selected_and_correct"]) for row in night) == 2,
        "night_failure_stages_sum_74": sum(int(row["targets"]) for row in read_csv("night_failure_summary.csv")) == 74,
        "train_selected_783": len(train) == 783,
        "train_background_168": sum(int(row["background"]) for row in train) == 168,
        "train_foreground_car_truck_607": sum(int(row["foreground_car_truck"]) for row in train) == 607,
        "train_foreground_other_8": sum(int(row["foreground_other"]) for row in train) == 8,
        "dev_frames_152": len(frames) == 152,
        "dev_selected_frames_78": sum(bool(row["selected_target_id"]) for row in frames) == 78,
        "road_small_night_2": any(row["view"] == "detector_auto" and row["subset"] == "night" and
            row["method"] == "road_small" and int(row["correct"]) == 2 for row in metrics),
        "road_small_mio_34": any(row["view"] == "detector_auto" and row["subset"] == "mio" and
            row["method"] == "road_small" and int(row["correct"]) == 34 for row in metrics),
        "road_small_truck_10": any(row["view"] == "detector_auto" and row["subset"] == "truck" and
            row["method"] == "road_small" and int(row["correct"]) == 10 for row in metrics),
        "road_small_covered_49": any(row["view"] == "detector_auto" and row["subset"] == "all" and
            row["method"] == "road_small" and int(row["covered"]) == 49 for row in metrics),
        "old_head_correct_50": any(row["view"] == "detector_auto" and row["subset"] == "all" and
            row["method"] == "old_vehicle_head" and int(row["correct"]) == 50 for row in metrics),
        "always_car_correct_54": any(row["view"] == "detector_auto" and row["subset"] == "all" and
            row["method"] == "always_car" and int(row["correct"]) == 54 for row in metrics),
        "rule_excludes_final_fitting": json.loads((HERE / "rule_summary.json").read_text(encoding="utf-8"))["selection_data"].endswith("final groups excluded"),
        "generic_formal_12863_of_23645": json.loads((HERE / "generic_mode_check.json").read_text(encoding="utf-8"))["matches_formal_total"],
        "generic_no_inference_rerun": not json.loads((HERE / "generic_mode_check.json").read_text(encoding="utf-8"))["inference_rerun"],
        "compact_summary_exists": (HERE / "summary.csv").exists(),
        "rule_not_adopted": not json.loads((HERE / "rule_summary.json").read_text(encoding="utf-8"))["adopted"],
        "final_evaluation_not_fitted": not json.loads((HERE / "final38_evaluation.json").read_text(encoding="utf-8"))["fitting_used"],
        "official_valid_box_1_vs_4": json.loads((HERE / "final38_evaluation.json").read_text(encoding="utf-8"))["official_legacy_vs_candidate_valid_box"]["total"] == {"oldloc_oldcls": 1, "newloc_newcls": 4},
    }
    for stage in ("no_suitable_candidate", "selected_another_vehicle", "suitable_but_not_selected", "selected_vehicle_class_wrong"):
        checks[f"error_view_{stage}"] = (HERE / "error_views" / f"{stage}.jpg").exists()
    result = dict(checks=checks, passed=sum(checks.values()), total=len(checks), all_passed=all(checks.values()))
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
