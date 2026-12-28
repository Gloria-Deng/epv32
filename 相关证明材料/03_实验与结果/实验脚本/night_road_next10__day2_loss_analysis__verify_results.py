#!/usr/bin/env python3
"""Verify the day-2 loss analysis against the archived independent validation."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
DAY1 = BENCH / "night_road_next10/day1_data_split"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    frames = read_csv(HERE / "frames.csv")
    targets = read_csv(HERE / "targets.csv")
    candidates = read_csv(HERE / "candidates.csv")
    old_targets = {row["target_id"]: row for row in read_csv(INDEPENDENT / "validation/targets.csv") if row["variant"] == "baseline_076"}
    old_frames = {row["frame_id"]: row for row in read_csv(INDEPENDENT / "validation/frames.csv") if row["variant"] == "baseline_076"}
    old_candidates = [row for row in read_csv(INDEPENDENT / "validation/candidates.csv") if row["variant"] == "baseline_076"]
    source_targets = {row["target_id"]: row for row in read_csv(INDEPENDENT / "targets.csv")}
    day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    score_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

    checks = {}
    checks["frame_count"] = len(frames) == 152
    checks["target_count"] = len(targets) == 182
    checks["candidate_count"] = len(candidates) == len(old_candidates)
    checks["unique_target_ids"] = len({row["target_id"] for row in targets}) == len(targets)
    checks["target_ids_match_archive"] = {row["target_id"] for row in targets} == set(old_targets)
    checks["legacy_selected_32"] = sum(int(row["selected"]) for row in targets) == 32
    checks["legacy_selected_and_correct_10"] = sum(int(row["selected_and_correct"]) for row in targets) == 10
    checks["legacy_suitable_47"] = sum(float(row["legacy_best_candidate_iou"]) >= 0.5 for row in targets) == 47
    checks["legacy_night_outside_74"] = sum(row["source"] == "traffic" and row["legacy_first_loss_stage"] == "outside_search_area" for row in targets) == 74
    checks["legacy_night_suitable_0"] = sum(row["source"] == "traffic" and float(row["legacy_best_candidate_iou"]) >= 0.5 for row in targets) == 0
    checks["corrected_night_suitable_9"] = sum(row["source"] == "traffic" and float(row["corrected_best_candidate_iou"]) >= 0.5 for row in targets) == 9
    checks["corrected_night_selected_5"] = sum(row["source"] == "traffic" and int(row["corrected_selected"]) for row in targets) == 5
    checks["corrected_night_correct_0"] = sum(row["source"] == "traffic" and int(row["corrected_selected_and_correct"]) for row in targets) == 0

    target_differences = []
    for row in targets:
        old = old_targets[row["target_id"]]
        for key in ("selected", "selected_owner", "locator_found", "candidate_count", "prediction"):
            if str(row[key]) != str(old[key]):
                target_differences.append((row["target_id"], key, row[key], old[key]))
        for key in ("chosen_iou", "best_candidate_iou", "best_candidate_confidence"):
            if abs(float(row[f"legacy_{key}"]) - float(old[key])) > 1e-12:
                target_differences.append((row["target_id"], key, row[f"legacy_{key}"], old[key]))
        for name in score_names:
            if int(row[f"score_{name}"]) != int(old[f"score_{name}"]):
                target_differences.append((row["target_id"], f"score_{name}", row[f"score_{name}"], old[f"score_{name}"]))
    checks["archived_target_values_match"] = not target_differences

    frame_differences = []
    for row in frames:
        old = old_frames[row["frame_id"]]
        for key in ("candidate_count", "candidate_count_ge_020", "chosen_candidate_index", "locator_found", "prediction"):
            if str(row[key]) != str(old[key]):
                frame_differences.append((row["frame_id"], key, row[key], old[key]))
        for key in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"):
            if abs(float(row[key]) - float(old[key])) > 1e-12:
                frame_differences.append((row["frame_id"], key, row[key], old[key]))
        for name in score_names:
            if int(row[f"score_{name}"]) != int(old[f"score_{name}"]):
                frame_differences.append((row["frame_id"], f"score_{name}", row[f"score_{name}"], old[f"score_{name}"]))
    checks["archived_frame_values_match"] = not frame_differences

    coordinate_differences = []
    for row in targets:
        source = source_targets[row["target_id"]]
        day1 = day1_targets[row["target_id"]]
        validation_box = tuple(float(source[key]) for key in ("left", "top", "width", "height"))
        actual_validation = tuple(float(row[key]) for key in ("validation_left", "validation_top", "validation_width", "validation_height"))
        corrected_box = tuple(float(day1[key]) for key in ("left", "top", "width", "height"))
        actual_corrected = tuple(float(row[key]) for key in ("corrected_left", "corrected_top", "corrected_width", "corrected_height"))
        if actual_validation != validation_box or actual_corrected != corrected_box:
            coordinate_differences.append(row["target_id"])
        if row["source"] == "traffic":
            legacy_box = tuple(float(day1[key]) for key in ("historical_left", "historical_top", "historical_width", "historical_height"))
            actual_legacy = tuple(float(row[key]) for key in ("legacy_pixel_left", "legacy_pixel_top", "legacy_pixel_width", "legacy_pixel_height"))
            if actual_legacy != legacy_box:
                coordinate_differences.append(row["target_id"])
    checks["three_coordinate_schemas_exact"] = not coordinate_differences

    allowed_stages = {
        "selected_correct", "selected_classification_wrong", "outside_search_area",
        "no_anchor_iou_050_short_lt4", "no_anchor_iou_050", "vehicle_class_filtered_by_other_class",
        "vehicle_score_below_0.10", "no_suitable_candidate_after_filter",
        "candidate_below_crop_threshold", "selection_owner_mismatch", "formal_priority_selected_other"}
    checks["stage_labels_valid"] = all(row[f"{prefix}first_loss_stage"] in allowed_stages
                                        for row in targets for prefix in ("legacy_", "legacy_pixel_", "corrected_"))
    checks["stage_sums_182"] = all(sum(Counter(row[f"{prefix}first_loss_stage"] for row in targets).values()) == 182
                                    for prefix in ("legacy_", "legacy_pixel_", "corrected_"))
    checks["raw_anchor_count_3549"] = all(int(row["raw_anchor_count"]) == 3549 for row in frames)
    checks["corrected_selected_owner_valid"] = all(
        row["corrected_selected_owner"] == row["corrected_json_annotation_id"]
        and float(row["corrected_chosen_iou"]) >= 0.5
        for row in targets if row["source"] == "traffic" and int(row["corrected_selected"]))

    mio = [row for row in targets if row["source"] == "mio"]
    confidence_field_difference = sum(
        float(row["legacy_best_candidate_confidence"]) < 0.2 <= float(row["legacy_suitable_candidate_max_confidence"])
        for row in mio)
    checks["best_confidence_field_difference_19"] = confidence_field_difference == 19

    result = dict(
        status="pass" if all(checks.values()) else "fail",
        checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
        archived_target_differences=target_differences[:20],
        archived_frame_differences=frame_differences[:20],
        coordinate_differences=coordinate_differences[:20],
        recomputed=dict(
            frames=len(frames), targets=len(targets), candidates=len(candidates),
            legacy_selected=sum(int(row["selected"]) for row in targets),
            legacy_selected_and_correct=sum(int(row["selected_and_correct"]) for row in targets),
            legacy_suitable=sum(float(row["legacy_best_candidate_iou"]) >= 0.5 for row in targets),
            corrected_night_suitable=sum(row["source"] == "traffic" and float(row["corrected_best_candidate_iou"]) >= 0.5 for row in targets),
            corrected_night_selected=sum(row["source"] == "traffic" and int(row["corrected_selected"]) for row in targets),
            corrected_night_selected_and_correct=sum(row["source"] == "traffic" and int(row["corrected_selected_and_correct"]) for row in targets),
            mio_best_confidence_field_difference=confidence_field_difference,
            frames_with_overlapping_candidates=sum(int(row["candidate_overlap_pairs_ge_050"]) > 0 for row in frames)))
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
