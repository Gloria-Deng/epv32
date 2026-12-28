#!/usr/bin/env python3
"""Verify the brightness A/B against day 2 and recompute paired changes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY2 = BENCH / "night_road_next10/day2_loss_analysis"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    frames = read_csv(HERE / "frames.csv")
    targets = read_csv(HERE / "targets.csv")
    candidates = read_csv(HERE / "candidates.csv")
    paired = read_csv(HERE / "paired_changes.csv")
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    day2_targets = {row["target_id"]: row for row in read_csv(DAY2 / "targets.csv")}
    day2_frames = {row["frame_id"]: row for row in read_csv(DAY2 / "frames.csv")}
    score_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

    checks = {}
    checks["frame_variant_rows"] = len(frames) == 304
    checks["target_variant_rows"] = len(targets) == 364
    checks["paired_rows"] = len(paired) == 182
    checks["baseline_candidates_2985"] = sum(row["variant"] == "baseline_076" for row in candidates) == 2985
    checks["gamma_candidates_2295"] = sum(row["variant"] == "gamma_050_076" for row in candidates) == 2295
    checks["gamma_fixed_050"] = summary["gamma"] == 0.5

    baseline_targets = {row["target_id"]: row for row in targets if row["variant"] == "baseline_076"}
    gamma_targets = {row["target_id"]: row for row in targets if row["variant"] == "gamma_050_076"}
    checks["baseline_overall"] = (
        sum(int(row["with_suitable_candidate"]) for row in baseline_targets.values()) == 56
        and sum(int(row["selected"]) for row in baseline_targets.values()) == 37
        and sum(int(row["selected_and_correct"]) for row in baseline_targets.values()) == 10)
    checks["baseline_mio"] = (
        sum(int(row["with_suitable_candidate"]) for row in baseline_targets.values() if row["source"] == "mio") == 47
        and sum(int(row["selected"]) for row in baseline_targets.values() if row["source"] == "mio") == 32
        and sum(int(row["selected_and_correct"]) for row in baseline_targets.values() if row["source"] == "mio") == 10)
    checks["baseline_night"] = (
        sum(int(row["with_suitable_candidate"]) for row in baseline_targets.values() if row["source"] == "traffic") == 9
        and sum(int(row["selected"]) for row in baseline_targets.values() if row["source"] == "traffic") == 5
        and sum(int(row["selected_and_correct"]) for row in baseline_targets.values() if row["source"] == "traffic") == 0)
    checks["gamma_overall"] = (
        sum(int(row["with_suitable_candidate"]) for row in gamma_targets.values()) == 49
        and sum(int(row["selected"]) for row in gamma_targets.values()) == 34
        and sum(int(row["selected_and_correct"]) for row in gamma_targets.values()) == 9)
    checks["gamma_night"] = (
        sum(int(row["with_suitable_candidate"]) for row in gamma_targets.values() if row["source"] == "traffic") == 10
        and sum(int(row["selected"]) for row in gamma_targets.values() if row["source"] == "traffic") == 5
        and sum(int(row["selected_and_correct"]) for row in gamma_targets.values() if row["source"] == "traffic") == 0)

    target_differences = []
    for target_id, row in baseline_targets.items():
        old = day2_targets[target_id]
        if int(row["with_suitable_candidate"]) != int(float(old["corrected_best_candidate_iou"]) >= 0.5):
            target_differences.append((target_id, "with_suitable_candidate", row["with_suitable_candidate"], old["corrected_best_candidate_iou"]))
        for key in ("selected", "selected_and_correct"):
            if str(row[key]) != str(old[f"corrected_{key}"]):
                target_differences.append((target_id, key, row[key], old[f"corrected_{key}"]))
        if str(row["prediction"]) != str(old["prediction"]):
            target_differences.append((target_id, "prediction", row["prediction"], old["prediction"]))
        for key in ("best_candidate_iou", "raw_vehicle_score_near", "chosen_iou"):
            if abs(float(row[key]) - float(old[f"corrected_{key}"])) > 1e-12:
                target_differences.append((target_id, key, row[key], old[f"corrected_{key}"]))
        for name in score_names:
            if int(row[f"score_{name}"]) != int(old[f"score_{name}"]):
                target_differences.append((target_id, f"score_{name}", row[f"score_{name}"], old[f"score_{name}"]))
    checks["baseline_matches_day2_targets"] = not target_differences

    baseline_frames = {row["frame_id"]: row for row in frames if row["variant"] == "baseline_076"}
    gamma_frames = {row["frame_id"]: row for row in frames if row["variant"] == "gamma_050_076"}
    frame_differences = []
    for frame_id, row in baseline_frames.items():
        old = day2_frames[frame_id]
        for key in ("candidate_count", "chosen_candidate_index", "locator_found", "prediction"):
            if str(row[key]) != str(old[key]):
                frame_differences.append((frame_id, key, row[key], old[key]))
        for key in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"):
            if abs(float(row[key]) - float(old[key])) > 1e-12:
                frame_differences.append((frame_id, key, row[key], old[key]))
    checks["baseline_matches_day2_frames"] = not frame_differences

    same_choice_score_differences = []
    same_choice_frames = 0
    for frame_id in baseline_frames:
        old, new = baseline_frames[frame_id], gamma_frames[frame_id]
        same_box = max(abs(float(old[key]) - float(new[key])) for key in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h")) < 1e-12
        if same_box:
            same_choice_frames += 1
            for name in score_names:
                if int(old[f"score_{name}"]) != int(new[f"score_{name}"]):
                    same_choice_score_differences.append((frame_id, name))
    checks["classification_uses_original_pixels"] = not same_choice_score_differences

    checks["night_new_suitable_2"] = sum(int(row["newly_suitable"]) for row in paired if row["source"] == "traffic") == 2
    checks["night_lost_suitable_1"] = sum(int(row["lost_suitable"]) for row in paired if row["source"] == "traffic") == 1
    checks["night_selected_unchanged"] = sum(int(row["newly_selected"]) for row in paired if row["source"] == "traffic") == 0 and sum(int(row["lost_selected"]) for row in paired if row["source"] == "traffic") == 0
    checks["mio_lost_correct_4"] = sum(int(row["lost_correct"]) for row in paired if row["source"] == "mio") == 4
    checks["mio_new_correct_3"] = sum(int(row["newly_correct"]) for row in paired if row["source"] == "mio") == 3
    checks["baseline_errors_1706"] = summary["variants"]["baseline_076"]["frame_errors"]["unmatched_candidates"] == 1706
    checks["gamma_errors_1281"] = summary["variants"]["gamma_050_076"]["frame_errors"]["unmatched_candidates"] == 1281
    checks["no_false_trigger_rate"] = summary["variants"]["baseline_076"]["frame_errors"].get("false_trigger_rate") is None

    result = dict(
        status="pass" if all(checks.values()) else "fail", checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
        baseline_target_differences=target_differences[:20], baseline_frame_differences=frame_differences[:20],
        same_choice_frames_checked=same_choice_frames, same_choice_score_differences=same_choice_score_differences[:20],
        recomputed=dict(
            baseline=dict(suitable=56, selected=37, correct=10),
            gamma=dict(suitable=49, selected=34, correct=9),
            night=dict(baseline_suitable=9, gamma_suitable=10, baseline_selected=5, gamma_selected=5, correct=0),
            mio=dict(baseline_suitable=47, gamma_suitable=39, baseline_selected=32, gamma_selected=29, baseline_correct=10, gamma_correct=9)))
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
