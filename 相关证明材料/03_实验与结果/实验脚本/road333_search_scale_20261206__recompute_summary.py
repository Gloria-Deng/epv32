#!/usr/bin/env python3
"""Recompute search-scale summaries from saved target, frame, candidate and INT8 files."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(HERE.parent / "image_vehicle_locator_20261205")]
from cifar_pixels import area_pixels, quantized_pixels
from vehicle_locator import square_view_pixels

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
STAGES = {"stage1_whole182": 182, "stage2_partial_outside111": 111}
VARIANTS = ["baseline_076", "local_zoom1p5", "central_square_100", "full_frame_3tiles"]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns=None):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def p95(values):
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95)) if values else 0.


def check_tile_coverage(frames):
    """Check the actual pixel rectangles sent to the detector, independently of their generator."""
    checked = 0
    failures = []
    tolerance = 1e-6
    for frame in frames:
        if frame["variant"] != "full_frame_3tiles":
            continue
        checked += 1
        width, height = int(frame["image_width"]), int(frame["image_height"])
        boxes = json.loads(frame["detector_pixel_boxes"])
        intervals = boxes if width >= height else [(y, x, bottom, right) for x, y, right, bottom in boxes]
        intervals = sorted(tuple(rect) for rect in intervals)
        long_side, short_side = max(width, height), min(width, height)
        unique_count = 1 if width == height else 3
        valid = (len(intervals) == len(set(intervals)) == int(frame["yolox_forward_calls"]) == unique_count
                 and abs(intervals[0][0]) < tolerance and abs(intervals[-1][2] - long_side) < tolerance
                 and all(abs(y) < tolerance and abs(end_y - short_side) < tolerance
                         and -tolerance <= x < end_x <= long_side + tolerance for x, y, end_x, end_y in intervals)
                 and all(nxt[0] <= prev[2] + tolerance for prev, nxt in zip(intervals, intervals[1:])))
        if not valid:
            failures.append(frame["photo"])
    return {"frames": checked, "failures": failures}


def metrics(target_rows, frame_rows, baseline_rows):
    baseline_selected = {row["road_target_id"] for row in baseline_rows if int(row["selected"])}
    baseline_correct = {row["road_target_id"] for row in baseline_rows if int(row["selected_and_correct"])}
    selected = {row["road_target_id"] for row in target_rows if int(row["selected"])}
    correct = {row["road_target_id"] for row in target_rows if int(row["selected_and_correct"])}
    locate = [float(row["locate_ms"]) for row in frame_rows]
    combined = [float(row["locate_and_classify_ms"]) for row in frame_rows]
    return {
        "targets": len(target_rows), "frames": len(frame_rows),
        "selected_targets": len(selected), "new_localizations_vs_baseline": len(selected - baseline_selected),
        "lost_localizations_vs_baseline": len(baseline_selected - selected),
        "selected_and_correct": len(correct), "new_final_correct_vs_baseline": len(correct - baseline_correct),
        "lost_final_correct_vs_baseline": len(baseline_correct - correct),
        "classification_correct_without_selection": sum(int(row["classification_correct_without_selection"]) for row in target_rows),
        "candidates": sum(int(row["candidate_count"]) for row in frame_rows),
        "candidates_ge_020": sum(int(row["candidate_count_ge_020"]) for row in frame_rows),
        "candidate_count_median": float(np.median([int(row["candidate_count"]) for row in frame_rows])),
        "candidate_count_p95": p95([int(row["candidate_count"]) for row in frame_rows]),
        "frames_with_candidates": sum(int(row["candidate_count"]) > 0 for row in frame_rows),
        "frames_formal_crop": sum(int(row["locator_found"]) for row in frame_rows),
        "yolox_forward_calls": sum(int(row["yolox_forward_calls"]) for row in frame_rows),
        "classifier_forward_calls": sum(int(row["classifier_forward_calls"]) for row in frame_rows),
        "locate_ms_median": float(np.median(locate)), "locate_ms_p95": p95(locate),
        "locate_and_classify_ms_median": float(np.median(combined)),
        "locate_and_classify_ms_p95": p95(combined),
        "classifier_and_crop_ms_median": float(np.median([float(row["classifier_and_crop_ms"]) for row in frame_rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    args = parser.parse_args()
    targets = read_csv(args.dir / "targets.csv")
    frames = read_csv(args.dir / "frames.csv")
    candidates = read_csv(args.dir / "candidates.csv")
    with np.load(args.dir / "views.npz", allow_pickle=False) as stored:
        pixels = stored["pixels"]
        expected_scores = stored["expected_scores"]
        ids = stored["ids"]
        rgb = stored["rgb"]

    target_groups = defaultdict(list)
    frame_groups = defaultdict(list)
    candidate_groups = defaultdict(list)
    for row in targets:
        target_groups[row["stage"], row["variant"]].append(row)
    for row in frames:
        frame_groups[row["stage"], row["variant"]].append(row)
    for row in candidates:
        candidate_groups[row["stage"], row["variant"]].append(row)

    view_lookup = {str(view_id): index for index, view_id in enumerate(ids)}
    frame_view_indices = [view_lookup[f"{row['stage']}|{row['source']}|{row['photo']}|{row['variant']}"] for row in frames]
    pixels = pixels[frame_view_indices]
    expected_scores = expected_scores[frame_view_indices]
    rgb = rgb[frame_view_indices]
    ids = ids[frame_view_indices]

    validation = {}
    coverage = check_tile_coverage(frames)
    validation["full_frame_tiles_checked"] = coverage["frames"]
    validation["full_frame_tiles_cover_source"] = not coverage["failures"]
    validation["target_ids_disjoint"] = not ({row["road_target_id"] for row in targets if row["stage"] == "stage1_whole182"} &
                                              {row["road_target_id"] for row in targets if row["stage"] == "stage2_partial_outside111"})
    validation["target_variant_rows"] = len(targets)
    validation["frame_variant_rows"] = len(frames)
    validation["candidate_rows"] = len(candidates)
    validation["view_rows"] = len(ids)
    validation["candidate_counts_match_frames"] = all(len(candidate_groups[key]) == sum(int(row["candidate_count"]) for row in rows)
                                                       for key, rows in frame_groups.items())
    validation["unique_view_ids"] = len(set(ids)) == len(ids)
    validation["frame_ids_match_views"] = set(ids) == {f"{row['stage']}|{row['source']}|{row['photo']}|{row['variant']}" for row in frames}
    validation["npz_scores_match_csv"] = all(
        np.array_equal(expected_scores[index], np.asarray([int(row[f"score_{name}"]) for name in CLASSES], dtype=np.int16))
        for index, row in enumerate(frames))
    validation["npz_pixels_match_rgb"] = np.array_equal(
        pixels, quantized_pixels(area_pixels(rgb.transpose(0, 3, 1, 2), 12)).transpose(0, 2, 3, 1))
    validation["predictions_match_scores"] = all(int(row["prediction"]) == int(expected_scores[index].argmax())
                                                  for index, row in enumerate(frames))
    validation["all_selected_iou_ge_050"] = all(float(row["chosen_iou"]) >= .5 for row in targets if int(row["selected"]))
    validation["all_selected_owner_is_target"] = all(row["selected_owner"] == row["road_target_id"] for row in targets if int(row["selected"]))
    validation["all_baseline_targets_unselected"] = all(not int(row["selected"]) for row in targets if row["variant"] == "baseline_076")
    validation["stage_target_counts"] = {stage: len({row["road_target_id"] for row in targets if row["stage"] == stage}) for stage in STAGES}
    run = json.loads((args.dir / "run_metadata.json").read_text(encoding="utf-8-sig"))
    frame_limit = run["smoke_test_limit_per_stage"]
    active_stages = sorted({row["stage"] for row in frames})
    expected_counts = dict(STAGES)
    if frame_limit:
        from run_experiment import frame_key, load_subsets
        for stage, original_targets in load_subsets().items():
            included_frames = set(sorted({frame_key(row) for row in original_targets})[:frame_limit])
            expected_counts[stage] = sum(frame_key(row) in included_frames for row in original_targets)
    validation["stage_target_counts_match"] = all(validation["stage_target_counts"][stage] == expected_counts[stage]
                                                  for stage in active_stages)
    validation["stage_variants_have_same_target_ids"] = all(
        len({tuple(sorted(row["road_target_id"] for row in rows)) for key, rows in target_groups.items() if key[0] == stage}) == 1
        for stage in active_stages)

    priority_errors, coordinate_errors, chosen_errors = [], [], []
    candidate_by_frame = defaultdict(list)
    for row in candidates:
        candidate_by_frame[row["stage"], row["variant"], row["source"], row["photo"]].append(row)
        confidence, width, height, cx, cy = (float(row[name]) for name in ("confidence", "w", "h", "cx", "cy"))
        priority = confidence * (.05 + np.sqrt(width * height)) * np.exp(-18 * ((cx - .5) ** 2 + (cy - .5) ** 2))
        priority_errors.append(abs(priority - float(row["priority"])))
    for frame in frames:
        rows = candidate_by_frame[frame["stage"], frame["variant"], frame["source"], frame["photo"]]
        if rows:
            chosen = [row for row in rows if int(row["is_formal_choice"])]
            chosen_errors.append(int(len(chosen) == 1 and int(chosen[0]["candidate_index"]) == int(frame["chosen_candidate_index"])))
            for row in rows:
                cx, cy, width, height = (float(row[name]) for name in ("cx", "cy", "w", "h"))
                left, top, right, bottom = square_view_pixels((int(frame["image_width"]), int(frame["image_height"])),
                                                               (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2))
                coordinate_errors.extend([abs(left - float(row["left_px"])), abs(top - float(row["top_px"])),
                                          abs(right - left - float(row["width_px"])), abs(bottom - top - float(row["height_px"]))])
    validation["priority_max_abs_error"] = max(priority_errors, default=0.)
    validation["coordinate_max_abs_error"] = max(coordinate_errors, default=0.)
    validation["all_frames_have_one_formal_choice_when_candidates"] = all(chosen_errors)
    validation["all_checks_passed"] = all(value for key, value in validation.items()
                                          if isinstance(value, bool) or key.endswith("match") or key.endswith("matches") or
                                          key in {"all_frames_have_one_formal_choice_when_candidates", "candidate_counts_match_frames"})
    validation["all_checks_passed"] = bool(validation["all_checks_passed"] and
                                           validation["priority_max_abs_error"] < 1e-12 and
                                           validation["coordinate_max_abs_error"] < 1e-9)

    summary = {"stages": {}, "groups": [], "validation": validation,
               "definitions": {
                   "new_localizations": "selected target IDs not selected by baseline_076 in the same stage",
                   "final_correct": "formal single-box selection owns the target and its 12x12 INT8 argmax equals the true class",
                   "candidate_threshold": 0.10, "crop_threshold": 0.20, "iou_threshold": 0.50,
                   "timing": "per-frame wall time; locate includes all detector tiles, preprocessing and priority; CPU only",
                   "day_night": "TrafficNight frames are night; MIO timestamps are not recorded and remain unknown",
               }}
    group_rows = []
    for stage in active_stages:
        baseline = target_groups[stage, "baseline_076"]
        summary["stages"][stage] = {}
        for variant in VARIANTS:
            if (stage, variant) not in target_groups:
                continue
            values = metrics(target_groups[stage, variant], frame_groups[stage, variant], baseline)
            summary["stages"][stage][variant] = values
            for field in ("source_group", "day_night", "vehicle_type"):
                categories = sorted({row[field] for row in baseline})
                for category in categories:
                    subset_targets = [row for row in target_groups[stage, variant] if row[field] == category]
                    subset_baseline = [row for row in baseline if row[field] == category]
                    group_photos = {row["photo"] for row in subset_baseline}
                    subset_frames = [row for row in frame_groups[stage, variant] if row["photo"] in group_photos]
                    group_values = metrics(subset_targets, subset_frames, subset_baseline)
                    record = {"stage": stage, "variant": variant, "group_field": field, "group_value": category, **group_values}
                    group_rows.append(record)
                    summary["groups"].append(record)
    summary["pipeline_with_unstudied_40_unchanged"] = {}
    complete = validation["stage_target_counts"] == STAGES
    for variant1, stage1 in (summary["stages"].get("stage1_whole182", {}) if complete else {}).items():
        for variant2, stage2 in summary["stages"]["stage2_partial_outside111"].items():
            summary["pipeline_with_unstudied_40_unchanged"][f"stage1_{variant1}__stage2_{variant2}"] = {
                "stage1_config": variant1, "stage2_config": variant2,
                "unstudied_targets": 40, "unstudied_baseline_selected": 22, "unstudied_baseline_final_correct": 9,
                "selected_targets_out_of_333": 22 + stage1["selected_targets"] + stage2["selected_targets"],
                "new_localizations_out_of_333": stage1["new_localizations_vs_baseline"] + stage2["new_localizations_vs_baseline"],
                "final_correct_out_of_333": 9 + stage1["selected_and_correct"] + stage2["selected_and_correct"],
                "new_final_correct_out_of_333": stage1["new_final_correct_vs_baseline"] + stage2["new_final_correct_vs_baseline"],
            }
    write_csv(args.dir / "summary_by_group.csv", group_rows)
    summary_rows = [{"stage": stage, "variant": variant, **values}
                    for stage, variants in summary["stages"].items() for variant, values in variants.items()]
    write_csv(args.dir / "summary.csv", summary_rows)
    write_csv(args.dir / "selected_targets.csv", [row for row in targets if int(row["selected"])], list(targets[0]))
    (args.dir / "summary_recomputed.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stages": summary["stages"], "validation": validation}, ensure_ascii=False, indent=2))
    if not validation["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
