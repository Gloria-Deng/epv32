#!/usr/bin/env python3
"""Verify shared one-to-one scoring without changing release inputs or reports."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
ROAD = BENCH / "day14_road_scoring"
UAV = BENCH / "day14_uav_samples"
PACKAGE_ROOT = next(parent for parent in HERE.parents if (parent / "02_验证与工具/tools/vehicle_matching.py").is_file())
WORKSPACE = PACKAGE_ROOT.parent
sys.path[:0] = [str(ROAD), str(UAV), str(PACKAGE_ROOT / "tools")]

import evaluate as nat_evaluate
from score_road import (CLASS_IDS, EXPECTED, build_unique_evaluation, reproduction_actual,
                        summarize)
from vehicle_matching import assign_unique, check_assignment_invariant, iou_xyxy


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def keyed(rows, fields):
    return {tuple(row[field] for field in fields): row for row in rows}


def csv_value(value):
    return str(value)


def differing(left, right, fields):
    return [field for field in fields if left[field] != right[field]]


def correct_tracks(targets):
    return {(row["combo"], row["source"], row["official_sequence_id"],
             row["annotation_id"], row["evaluation_class"])
            for row in targets if int(row["unique_and_correct"])}


def rescore_nat(images, annotations):
    by_image = defaultdict(list)
    for row in annotations:
        by_image[row["image_id"]].append(row)
    targets = []
    for image in images:
        chosen = tuple(float(image["chosen_" + name]) for name in ("left", "top", "width", "height"))
        truths = by_image[image["image_id"]]
        detections = [{"output_id": "0", "box": chosen}] if image["locator_found"] == "1" else []
        assignments = assign_unique(detections, truths, box_format="xywh")
        owners = {match["annotation_id"] for match in assignments}
        for truth in truths:
            selected = truth["annotation_id"] in owners
            targets.append({
                "config": image["config"], "backend": image["backend"], "image_id": image["image_id"],
                "official_sequence_id": image["official_sequence_id"], "annotation_id": truth["annotation_id"],
                "evaluation_class": truth["evaluation_class"], "selected": int(selected),
                "selected_and_correct": int(selected and CLASS_IDS.get(truth["evaluation_class"]) == int(image["prediction"])),
                "chosen_iou": iou_xyxy(chosen, truth, box_format="xywh"),
                "prediction": image["prediction"], "road_status": image["road_status"],
            })
    return targets


def compare_orders(images, targets, annotations, out, prefix, nat=False):
    if nat:
        variants = {"original": annotations, "reversed": list(reversed(annotations)),
                    "annotation_id_sorted": sorted(annotations, key=lambda row: row["annotation_id"])}
        results = {name: rescore_nat(images, rows) for name, rows in variants.items()}
        image_key = ("config", "image_id")
        target_key = ("config", "image_id", "annotation_id")
        owner_field, correct_field = "selected", "selected_and_correct"
        track_fields = ("config", "official_sequence_id", "annotation_id", "evaluation_class")
    else:
        variants = {"original": annotations, "reversed": list(reversed(annotations)),
                    "annotation_id_sorted": sorted(annotations, key=lambda row: row["annotation_id"])}
        built = {name: build_unique_evaluation(images, targets, rows) for name, rows in variants.items()}
        results = {name: value[1] for name, value in built.items()}
        image_key = ("combo", "image_id")
        target_key = ("combo", "image_id", "annotation_id")
        owner_field, correct_field = "unique_selected", "unique_and_correct"
        track_fields = ("combo", "source", "official_sequence_id", "annotation_id", "evaluation_class")

    target_maps = {name: keyed(rows, target_key) for name, rows in results.items()}
    track_sets = {name: {tuple(row[field] for field in track_fields) for row in rows if int(row[correct_field])}
                  for name, rows in results.items()}
    target_differences = {}
    for name in ("reversed", "annotation_id_sorted"):
        target_differences[name] = sum(
            any(target_maps[name][key][field] != target_maps["original"][key][field]
                for field in (owner_field, correct_field, "chosen_iou" if nat else "unique_iou"))
            for key in target_maps["original"])

    if nat:
        image_maps = {name: keyed(images, image_key) for name in ("original", "reversed", "annotation_id_sorted")}
        owner_by_image = {name: defaultdict(set) for name in variants}
        for name, rows in results.items():
            for row in rows:
                if int(row[owner_field]):
                    owner_by_image[name][tuple(row[field] for field in image_key)].add(row["annotation_id"])
        image_differences = {}
        for name in ("reversed", "annotation_id_sorted"):
            image_differences[name] = sum(owner_by_image[name][key] != owner_by_image["original"][key]
                                          for key in owner_by_image["original"])
        per_image_rows = []
        for key in image_maps["original"]:
            row = {field: image_maps["original"][key][field] for field in image_key}
            for name in variants:
                owners = sorted(owner_by_image[name][key])
                row[f"{name}_owners"] = ";".join(owners)
            row["all_orders_equal"] = len({row[f"{name}_owners"] for name in variants}) == 1
            per_image_rows.append(row)
    else:
        image_maps = {name: keyed(value[0], image_key) for name, value in built.items()}
        image_fields = ("unique_owner", "unique_iou", owner_field, correct_field)
        image_differences = {name: sum(any(image_maps[name][key][field] != image_maps["original"][key][field]
                                          for field in image_fields) for key in image_maps["original"])
                             for name in ("reversed", "annotation_id_sorted")}
        per_image_rows = []
        for key in image_maps["original"]:
            row = {field: image_maps["original"][key][field] for field in image_key}
            for name in variants:
                for field in image_fields:
                    row[f"{name}_{field}"] = image_maps[name][key][field]
            row["all_orders_equal"] = all(not image_differences[name] for name in image_differences)
            per_image_rows.append(row)
        for name in ("reversed", "annotation_id_sorted"):
            if track_sets[name] != track_sets["original"]:
                image_differences[name] += 1

    per_target_rows = []
    for key in target_maps["original"]:
        row = {field: target_maps["original"][key][field] for field in target_key}
        for name in variants:
            for field in (owner_field, correct_field, "chosen_iou" if nat else "unique_iou"):
                row[f"{name}_{field}"] = target_maps[name][key][field]
        row["all_orders_equal"] = all(
            all(row[f"{name}_{field}"] == row[f"original_{field}"]
                for field in (owner_field, correct_field, "chosen_iou" if nat else "unique_iou"))
            for name in variants)
        per_target_rows.append(row)

    write_csv(out / f"{prefix}_order_per_image.csv", per_image_rows)
    write_csv(out / f"{prefix}_order_per_target.csv", per_target_rows)
    result = {
        "orders": list(variants), "per_image_rows": len(per_image_rows), "per_target_rows": len(per_target_rows),
        "per_image_differences": image_differences, "per_target_differences": target_differences,
        "correct_track_sets_equal": all(track_sets[name] == track_sets["original"] for name in variants),
        "all_passed": (not any(image_differences.values()) and not any(target_differences.values()) and
                       all(track_sets[name] == track_sets["original"] for name in variants)),
    }
    result["correct_track_set_size"] = len(track_sets["original"])
    write_json(out / f"{prefix}_order_summary.json", result)
    return result


def real_candidate_check(frames, annotations, out, data_root=None):
    truths_by_image = defaultdict(list)
    for row in annotations:
        truths_by_image[row["image_id"]].append(row)
    preparation = nat_evaluate.RoadPreparation("aerial", locator_model=nat_evaluate.LOCATOR)
    candidate_rows, frame_rows = [], []
    all_invariants = True
    for frame in frames:
        if data_root is None:
            path = WORKSPACE / frame["local_image"]
        else:
            nested = data_root / frame["local_image"]
            path = nested if nested.is_file() else data_root / Path(frame["local_image"]).name
        with path.open("rb") as stream:
            preparation.prepare(stream, 12)
        selection = preparation.last_selection
        candidates = selection["candidate_pixels"]
        confidence = selection["candidate_confidence"]
        valid_indices = [index for index, box in enumerate(candidates)
                         if float(confidence[index]) >= .20 and min(box[2:4]) > 0]
        detections = [{"output_id": f"candidate_{index:02d}", "box": candidates[index]}
                      for index in valid_indices]
        truths = truths_by_image[frame["image_id"]]
        assignments = assign_unique(detections, truths, box_format="xywh")
        invariant = check_assignment_invariant(detections, assignments)
        all_invariants &= invariant
        assigned_outputs = {match["output_id"]: match for match in assignments}
        qualifying_by_truth = defaultdict(int)
        multi_truth_candidates = 0
        for index in valid_indices:
            box = candidates[index]
            overlaps = [iou_xyxy(box, truth, box_format="xywh") for truth in truths]
            multi_truth_candidates += sum(value >= .5 for value in overlaps) > 1
            for truth, overlap in zip(truths, overlaps):
                qualifying_by_truth[truth["annotation_id"]] += overlap >= .5
            match = assigned_outputs.get(f"candidate_{index:02d}")
            candidate_rows.append({
                "image_id": frame["image_id"], "official_sequence_id": frame["official_sequence_id"],
                "output_id": f"candidate_{index:02d}", "confidence": confidence[index],
                "left": box[0], "top": box[1], "width": box[2], "height": box[3],
                "truths_over_iou_0_5": sum(value >= .5 for value in overlaps),
                "assigned_annotation_id": match["annotation_id"] if match else "",
                "assigned_iou": match["iou"] if match else 0.,
            })
        frame_rows.append({
            "image_id": frame["image_id"], "vehicle_status": frame["vehicle_status"],
            "truths": len(truths), "raw_detector_candidates": len(candidates),
            "valid_detector_candidates": len(detections), "assignments": len(assignments),
            "one_to_one": int(invariant),
            "truths_with_multiple_qualifying_candidates": sum(value > 1 for value in qualifying_by_truth.values()),
            "candidates_overlapping_multiple_truths": multi_truth_candidates,
            "chosen_candidate_index": selection["chosen_candidate_index"],
            "chosen_found": int(selection["found"]),
        })
    write_csv(out / "nat_real_candidate_assignments.csv", candidate_rows)
    write_csv(out / "nat_real_candidate_frames.csv", frame_rows)
    multi_frames = [row for row in frame_rows if row["valid_detector_candidates"] > 1]
    overlap_frames = [row for row in frame_rows if row["candidates_overlapping_multiple_truths"] > 0]
    competing_truth_frames = [row for row in frame_rows if row["truths_with_multiple_qualifying_candidates"] > 0]
    result = {
        "source": "actual frozen NAT2021 JPG files and the existing YOLOX locator",
        "valid_candidate_rule": "confidence >= 0.20 and positive width/height, matching RoadPreparation",
        "box_format": "xywh", "frames": len(frame_rows),
        "candidate_rows": len(candidate_rows), "all_one_to_one": all_invariants,
        "multi_candidate_frames": len(multi_frames), "multi_candidate_image_ids": [row["image_id"] for row in multi_frames],
        "competing_truth_frames": len(competing_truth_frames),
        "competing_truth_image_ids": [row["image_id"] for row in competing_truth_frames],
        "overlapping_multi_truth_frames": len(overlap_frames),
        "overlapping_multi_truth_image_ids": [row["image_id"] for row in overlap_frames],
        "all_passed": all_invariants and bool(multi_frames) and bool(competing_truth_frames),
    }
    write_json(out / "nat_real_candidate_checks.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nat-evaluation", type=Path, default=HERE / "nat_host")
    parser.add_argument("--road-only", action="store_true")
    parser.add_argument("--skip-real-candidates", action="store_true")
    parser.add_argument("--data-root", type=Path, help="directory containing the frozen NAT2021 JPG files")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks = {}

    images = read_csv(ROAD / "inputs/day13_per_image.csv")
    targets = read_csv(ROAD / "inputs/day13_per_target.csv")
    annotations = read_csv(ROAD / "inputs/day13_annotations.csv")
    historical_images = read_csv(ROAD / "per_image_unique.csv")
    historical_targets = read_csv(ROAD / "per_target_unique.csv")
    current_images, current_targets, _, _, _ = build_unique_evaluation(images, targets, annotations)
    def normalized(rows, fields):
        return {key: {field: csv_value(value) for field, value in row.items()}
                for key, row in keyed(rows, fields).items()}

    checks["road_152_per_image_exact"] = (len(current_images) == 152 and
        normalized(current_images, ("combo", "image_id")) ==
        normalized(historical_images, ("combo", "image_id")))
    checks["road_624_per_target_exact"] = (len(current_targets) == 624 and
        normalized(current_targets, ("combo", "image_id", "annotation_id")) ==
        normalized(historical_targets, ("combo", "image_id", "annotation_id")))
    recomputed_dir = args.out / "road_recomputed"
    if recomputed_dir.is_dir():
        checks["road_recomputed_152_exact"] = keyed(read_csv(recomputed_dir / "per_image_unique.csv"),
            ("combo", "image_id")) == keyed(historical_images, ("combo", "image_id"))
        checks["road_recomputed_624_exact"] = keyed(read_csv(recomputed_dir / "per_target_unique.csv"),
            ("combo", "image_id", "annotation_id")) == keyed(historical_targets, ("combo", "image_id", "annotation_id"))
        summary = json.loads((recomputed_dir / "summary.json").read_text(encoding="utf-8"))
        checks["road_recomputed_all_passed"] = summary["all_passed"]
        checks["road_four_combo_values"] = reproduction_actual(summary["four_combos"]) == EXPECTED
    checks["road_order_invariance"] = compare_orders(images, targets, annotations, args.out, "road")

    nat_annotations = read_csv(UAV / "annotations.csv")
    if not args.road_only:
        nat_images = read_csv(args.nat_evaluation / "per_image.csv")
        nat_targets = read_csv(args.nat_evaluation / "per_target.csv")
        old_host_images = read_csv(UAV / "evaluation_host/per_image.csv")
        old_host_targets = read_csv(UAV / "evaluation_host/per_target.csv")
        nat_key = ("config", "image_id")
        nat_target_key = (*nat_key, "annotation_id")
        checks["nat_host_24_per_image_exact"] = keyed(nat_images, nat_key) == keyed(old_host_images, nat_key)
        checks["nat_host_48_per_target_exact"] = keyed(nat_targets, nat_target_key) == keyed(old_host_targets, nat_target_key)
        board_images = read_csv(UAV / "evaluation_board/per_image.csv")
        board_targets = read_csv(UAV / "evaluation_board/per_target.csv")
        checks["nat_board_48_rescored_exact"] = (normalized(rescore_nat(board_images, nat_annotations), nat_target_key) ==
                                                normalized(board_targets, nat_target_key))
        summary = json.loads((args.nat_evaluation / "summary.json").read_text(encoding="utf-8"))
        metrics = {key: value["metrics"] for key, value in summary["configs"].items()}
        checks["nat_both_configs_4_of_24"] = all(
            item["vehicle_targets"] == 24 and item["selected_and_correct"] == 4 for item in metrics.values())
        checks["nat_order_invariance"] = compare_orders(nat_images, nat_targets, nat_annotations, args.out, "nat", nat=True)
        if not args.skip_real_candidates:
            checks["nat_real_candidates"] = real_candidate_check(
                read_csv(UAV / "frames.csv"), nat_annotations, args.out, args.data_root)

    result = {"all_passed": all(item["all_passed"] if isinstance(item, dict) else item for item in checks.values()),
              "checks": checks}
    write_json(args.out / "validation_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
