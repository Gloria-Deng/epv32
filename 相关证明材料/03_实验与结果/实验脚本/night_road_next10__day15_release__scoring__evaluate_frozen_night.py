#!/usr/bin/env python3
"""用正式取景、整数分类和共享一对一匹配复算第15天冻结的18帧。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
PACKAGE_ROOT = next(parent for parent in HERE.parents if (parent / "02_验证与工具/tools/road_preparation.py").is_file())
WORKSPACE = PACKAGE_ROOT.parent
sys.path.insert(0, str(RELEASE / "multi_object"))
from evaluate_multi_object import (CLASSES, CLASS_IDS, CONFIGS, LOCATOR, RoadPreparation,
                                   classify, decide_road, image_reference, match_outputs, read_csv)
from vehicle_matching import check_assignment_invariant

IMAGE_FIELDS = ["config", "max_objects", "split", "sequence", "image", "scene", "status",
                "annotations", "calls", "located", "reported", "matched", "correct",
                "correct_car", "correct_truck"]
GROUPS = {
    "development": lambda frame: frame["freeze_status"] == "frozen_development",
    "independent": lambda frame: frame["freeze_status"] == "frozen_independent",
    "road_no_vehicle": lambda frame: frame["road_use"] == "no_vehicle" and frame["scene"] == "夜间道路",
    "park_walkway": lambda frame: frame["road_use"] == "no_vehicle" and frame["scene"] == "夜间园区步道",
}


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"no rows for {path}")
        fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rounded_box(box):
    if isinstance(box, dict):
        box = (box["left"], box["top"], box["width"], box["height"])
    x, y, width, height = map(float, box)
    return x, y, x + width, y + height


def pixel_box_text(box):
    return ";".join(f"{value:.6f}".rstrip("0").rstrip(".") for value in box)


def crop_mean_luma(source, xyxy_text):
    box = tuple(int(round(float(value))) for value in xyxy_text.split(";"))
    with Image.open(source) as image:
        return float(np.asarray(image.crop(box).convert("L")).mean())


def assignments_by_output(matches):
    return {match["output_id"]: annotation_id for annotation_id, match in matches.items()}


def invariant_checks(outputs, truths, matches):
    owners = assignments_by_output(matches)
    output_ids = [str(index) for index, _ in enumerate(outputs)]
    detections = [{"output_id": output_id, "box": rounded_box(output)}
                  for output_id, output in zip(output_ids, outputs, strict=True)]
    return {
        "one_to_one": (len(set(owners.values())) == len(owners)
                       and check_assignment_invariant(detections, [
                           {**match, "annotation_id": annotation_id}
                           for annotation_id, match in matches.items()])),
        "order_invariant": (matches == match_outputs(outputs, list(reversed(truths)))
                            and matches == match_outputs(outputs, sorted(truths, key=lambda row: row["annotation_id"]))),
    }


def draw_false_positives(source, path, boxes):
    image = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    for row in boxes:
        x0, y0, x1, y1 = [int(round(float(value))) for value in row["xyxy_pixels"].split(";")]
        draw.rectangle((x0, y0, x1, y1), outline=(255, 70, 30), width=3)
        draw.text((x0 + 3, max(0, y0 - 13)),
                  f"P{row['object_index']} {row['predicted_class_name']} {float(row['confidence']):.2f}",
                  fill=(255, 230, 40))
    image.save(path, quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, default=RELEASE / "night_sequences")
    parser.add_argument("--expected", type=Path,
                        default=RELEASE / "night_frozen_evaluation/expected_108.csv")
    parser.add_argument("--out", type=Path, default=RELEASE / "night_frozen_evaluation")
    args = parser.parse_args()
    data, out = args.sequences, args.out
    out.mkdir(parents=True, exist_ok=True)
    overlay_dir = data / "N04043_false_positives"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    all_frames = read_csv(data / "frames_reviewed.csv")
    frames = [row for row in all_frames if row["freeze_status"].startswith("frozen_")]
    annotations = [row for row in read_csv(data / "annotations_reviewed.csv") if row["freeze_status"].startswith("frozen_")]
    truths = defaultdict(list)
    for row in annotations:
        truths[row["image_id"]].append(row)
    truth_lumas = {}
    for truth in annotations:
        frame = next(frame for frame in frames if frame["image_id"] == truth["image_id"])
        with Image.open(data / "raw_frames" / Path(frame["local_image"]).name) as image:
            box = tuple(int(round(float(truth[key]))) for key in ("x1", "y1", "x2", "y2"))
            truth_lumas[truth["annotation_id"]] = float(np.asarray(image.crop(box).convert("L")).mean())
    input_checks = {
        "accepted_frames_18": len(frames) == 18,
        "rejected_frames_excluded": len(all_frames) - len(frames) == 2
                                    and all(row["image_id"] != "day15_N05007_0000" and row["image_id"] != "day15_N05007_2000"
                                            for row in frames),
        "accepted_annotations_37": len(annotations) == 37,
        "development_10_frames_23_boxes": sum(row["freeze_status"] == "frozen_development" for row in frames) == 10
                                            and sum(row["split"] == "development" for row in annotations) == 23,
        "independent_8_frames_14_boxes": sum(row["freeze_status"] == "frozen_independent" for row in frames) == 8
                                           and sum(row["split"] == "independent_evaluation_candidate" for row in annotations) == 14,
        "road_negative_3_frames": sum(GROUPS["road_no_vehicle"](row) for row in frames) == 3,
        "park_walkway_5_frames": sum(GROUPS["park_walkway"](row) for row in frames) == 5,
        "image_hashes_match": all(sha256(data / "raw_frames" / Path(row["local_image"]).name) == row["image_sha256"]
                                  for row in frames),
    }

    references = {name: image_reference(path, True) for name, path in CONFIGS.items()}
    preparations = {(name, count): RoadPreparation("aerial", locator_model=LOCATOR, max_objects=count)
                    for name in CONFIGS for count in (1, 2, 3)}
    image_rows, object_rows, target_rows = [], [], []
    false_positive_rows = []
    for frame_index, frame in enumerate(frames, 1):
        path = data / "raw_frames" / Path(frame["local_image"]).name
        frame_truths = truths[frame["image_id"]]
        for config in CONFIGS:
            size, reference = references[config]
            for count in (1, 2, 3):
                preparation = preparations[(config, count)]
                with path.open("rb") as stream:
                    if count == 1:
                        pixels, _ = preparation.prepare(stream, size)
                        items = [{"pixels": pixels, "selection": preparation.last_selection}]
                    else:
                        items = preparation.prepare_objects(stream, size)
                outputs, records = [], []
                for object_index, item in enumerate(items):
                    scores, prediction = classify(reference, item["pixels"])
                    selection = item["selection"]
                    decision = decide_road(selection, prediction)
                    record = {
                        "config": config, "max_objects": count, "split": frame["freeze_status"],
                        "sequence": frame["official_sequence_id"], "image": frame["image_id"],
                        "scene": frame["scene"], "status": frame["reviewed_vehicle_status"],
                        "object_index": object_index,
                        "is_fallback": int(selection.get("is_fallback", False)),
                        "located": int(decision["located"]),
                        "reported_vehicle": int(decision["report_vehicle"]),
                        "road_status": decision["status"],
                        "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                        "confidence": float(selection.get("chosen", (0, 0, 0, 0, 0))[4]),
                        "left": float(decision["selected_box_pixels"][0]) if decision["located"] else 0.,
                        "top": float(decision["selected_box_pixels"][1]) if decision["located"] else 0.,
                        "width": float(decision["selected_box_pixels"][2]) if decision["located"] else 0.,
                        "height": float(decision["selected_box_pixels"][3]) if decision["located"] else 0.,
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                    }
                    records.append(record)
                    object_rows.append(record)
                    if decision["located"]:
                        x, y, width, height = decision["selected_box_pixels"]
                        outputs.append({"left": x, "top": y, "width": width, "height": height,
                                        "prediction": prediction})
                matches = match_outputs(outputs, frame_truths)
                invariants = invariant_checks(outputs, frame_truths, matches)
                owners = assignments_by_output(matches)
                correct = [truth for truth in frame_truths
                           if matches.get(truth["annotation_id"], {}).get("selected_and_correct")]
                labels = Counter(truth["evaluation_class"] for truth in correct)
                image_row = {
                    "config": config, "max_objects": count, "split": frame["freeze_status"],
                    "sequence": frame["official_sequence_id"], "image": frame["image_id"],
                    "scene": frame["scene"], "status": frame["reviewed_vehicle_status"],
                    "annotations": len(frame_truths), "calls": len(items), "located": len(outputs),
                    "reported": sum(row["reported_vehicle"] for row in records), "matched": len(matches),
                    "correct": len(correct), "correct_car": labels["car"], "correct_truck": labels["truck"],
                    "one_to_one": int(invariants["one_to_one"]),
                    "order_invariant": int(invariants["order_invariant"]),
                }
                image_rows.append(image_row)
                for record in records:
                    output_id = str(record["object_index"]) if record["located"] else ""
                    owner = owners.get(output_id, "")
                    record["assigned_annotation_id"] = owner
                    record["assigned_iou"] = matches[owner]["iou"] if owner else 0.
                    record["selected_and_correct"] = matches[owner]["selected_and_correct"] if owner else 0
                    record["false_positive_vehicle_box"] = int(record["reported_vehicle"] and not owner)
                for truth in frame_truths:
                    match = matches.get(truth["annotation_id"], {})
                    target_rows.append({
                        "config": config, "max_objects": count, "split": frame["freeze_status"],
                        "sequence": frame["official_sequence_id"], "image": frame["image_id"],
                        "annotation_id": truth["annotation_id"], "evaluation_class": truth["evaluation_class"],
                        "truth_x1": truth["x1"], "truth_y1": truth["y1"], "truth_x2": truth["x2"], "truth_y2": truth["y2"],
                        "truth_crop_mean_luma": truth_lumas[truth["annotation_id"]],
                        "selected": match.get("selected", 0), "selected_and_correct": match.get("selected_and_correct", 0),
                        "output_id": match.get("output_id", ""), "iou": match.get("iou", 0.),
                    })
                if frame["official_sequence_id"] == "N04043":
                    for record in records:
                        if record["false_positive_vehicle_box"]:
                            box = (record["left"], record["top"], record["width"], record["height"])
                            false_positive_rows.append({
                                "config": config, "max_objects": count, "image": frame["image_id"],
                                "sequence": frame["official_sequence_id"], "object_index": record["object_index"],
                                "xywh_pixels": pixel_box_text(box), "xyxy_pixels": pixel_box_text(rounded_box(box)),
                                "confidence": record["confidence"], "prediction": record["prediction"],
                                "predicted_class_name": record["predicted_class_name"],
                                "source_image": str(path.relative_to(WORKSPACE)),
                                "mean_luma": frame["mean_luma"],
                                "crop_mean_luma": crop_mean_luma(path, pixel_box_text(rounded_box(box))),
                                "failure_stage": "localization_false_positive",
                                "reason": "第二人已确认原图无车；定位器把背景选成候选，分类器随后确认汽车或卡车。",
                            })
        print(f"{frame_index}/{len(frames)} {frame['image_id']}", flush=True)

    config_order = {name: index for index, name in enumerate(CONFIGS)}
    frame_order = {frame["image_id"]: index for index, frame in enumerate(frames)}
    image_rows.sort(key=lambda row: (config_order[row["config"]], row["max_objects"], frame_order[row["image"]]))
    object_rows.sort(key=lambda row: (config_order[row["config"]], row["max_objects"],
                                      frame_order[row["image"]], row["object_index"]))
    target_rows.sort(key=lambda row: (config_order[row["config"]], row["max_objects"],
                                      frame_order[row["image"]], row["annotation_id"]))

    # 两份接受帧的每个设置都单独保存带框原图；坐标保存在同一CSV。
    for config in CONFIGS:
        for count in (1, 2, 3):
            for frame in frames:
                if frame["official_sequence_id"] != "N04043":
                    continue
                rows = [row for row in false_positive_rows
                        if (row["config"], row["max_objects"], row["image"]) == (config, count, frame["image_id"])]
                path = data / "raw_frames" / Path(frame["local_image"]).name
                output = overlay_dir / f"{config}_K{count}_{frame['image_id']}.jpg"
                draw_false_positives(path, output, rows)
    for index, row in enumerate(false_positive_rows):
        source = WORKSPACE / row["source_image"]
        coordinates = tuple(int(round(float(value))) for value in row["xyxy_pixels"].split(";"))
        with Image.open(source) as image:
            image.crop(coordinates).resize((192, 192)).save(
                overlay_dir / f"crop_{index + 1:02d}_{row['config']}_K{row['max_objects']}_{row['image']}_P{row['object_index']}.jpg",
                quality=95)

    # 108行逐字段核对，包括行序、分母、定位数、报车数、匹配数、分类次数。
    expected = read_csv(args.expected)
    expected_fields = list(expected[0])
    expected_map = {(row["config"], row["max_objects"], row["image"]): row for row in expected}
    actual_map = {(row["config"], str(row["max_objects"]), row["image"]): row for row in image_rows}
    differences = []
    for key, expected_row in expected_map.items():
        actual_row = actual_map.get(key)
        if actual_row is None:
            differences.append({"config": key[0], "max_objects": key[1], "image": key[2],
                                "field": "row", "expected": "present", "actual": "missing"})
            continue
        for field in expected_fields:
            if str(expected_row[field]) != str(actual_row[field]):
                differences.append({"config": key[0], "max_objects": key[1], "image": key[2],
                                    "field": field, "expected": expected_row[field], "actual": actual_row[field]})
    for key in actual_map.keys() - expected_map.keys():
        differences.append({"config": key[0], "max_objects": key[1], "image": key[2],
                            "field": "row", "expected": "missing", "actual": "present"})
    expected_reproduction = {
        "expected_file": str(args.expected), "expected_rows": len(expected), "actual_rows": len(image_rows),
        "field_count": len(expected_fields), "difference_count": len(differences),
        "row_order_equal": [tuple(str(row[field]) for field in ("config", "max_objects", "image")) for row in expected]
                           == [tuple(str(row[field]) for field in ("config", "max_objects", "image")) for row in image_rows],
        "all_108_rows_exact": (len(expected) == len(image_rows) == 108 and not differences
                               and [tuple(str(row[field]) for field in ("config", "max_objects", "image")) for row in expected]
                               == [tuple(str(row[field]) for field in ("config", "max_objects", "image")) for row in image_rows]),
    }
    write_json(out / "expected_reproduction.json", expected_reproduction)
    write_csv(out / "expected_differences.csv", differences,
              ["config", "max_objects", "image", "field", "expected", "actual"])

    group_rows, sequence_rows = [], []
    for config in CONFIGS:
        for count in (1, 2, 3):
            for group, rule in GROUPS.items():
                selected_frames = [frame for frame in frames if rule(frame)]
                selected = [row for row in image_rows
                            if (row["config"], row["max_objects"]) == (config, count)
                            and row["image"] in {frame["image_id"] for frame in selected_frames}]
                selected_targets = [row for row in target_rows
                                    if (row["config"], row["max_objects"]) == (config, count)
                                    and row["image"] in {frame["image_id"] for frame in selected_frames}]
                group_rows.append({
                    "config": config, "max_objects": count, "group": group,
                    "sequences": len({row["official_sequence_id"] for row in selected_frames}),
                    "frames": len(selected), "vehicle_frames": sum(row["status"] == "vehicle" for row in selected),
                    "no_vehicle_frames": sum(row["status"] == "no_vehicle" for row in selected),
                    "annotations": sum(row["annotations"] for row in selected),
                    "located": sum(row["located"] for row in selected),
                    "reported": sum(row["reported"] for row in selected),
                    "matched": sum(row["matched"] for row in selected), "correct": sum(row["correct"] for row in selected),
                    "correct_car": sum(row["correct_car"] for row in selected),
                    "correct_truck": sum(row["correct_truck"] for row in selected),
                    "correct_vehicle_frames": sum(row["correct"] > 0 for row in selected if row["status"] == "vehicle"),
                    "false_negative_frames": sum(row["status"] == "no_vehicle" and row["reported"] > 0 for row in selected),
                    "false_positive_boxes": sum(row["reported"] - row["matched"] for row in selected if row["status"] == "no_vehicle"),
                    "classification_calls": sum(row["calls"] for row in selected),
                    "all_one_to_one": all(row["one_to_one"] for row in selected),
                    "all_order_invariant": all(row["order_invariant"] for row in selected),
                })
            for sequence in sorted({frame["official_sequence_id"] for frame in frames}):
                selected = [row for row in image_rows
                            if (row["config"], row["max_objects"], row["sequence"]) == (config, count, sequence)]
                selected_targets = [row for row in target_rows
                                    if (row["config"], row["max_objects"], row["sequence"]) == (config, count, sequence)]
                sequence_rows.append({
                    "config": config, "max_objects": count, "sequence": sequence,
                    "split": selected[0]["split"], "scene": selected[0]["scene"], "status": selected[0]["status"],
                    "frames": len(selected), "annotations": sum(row["annotations"] for row in selected),
                    "matched": sum(row["matched"] for row in selected), "correct": sum(row["correct"] for row in selected),
                    "correct_car": sum(row["correct_car"] for row in selected),
                    "correct_truck": sum(row["correct_truck"] for row in selected),
                    "reported": sum(row["reported"] for row in selected),
                    "false_negative_frames": sum(row["status"] == "no_vehicle" and row["reported"] > 0 for row in selected),
                    "false_positive_boxes": sum(row["reported"] - row["matched"] for row in selected if row["status"] == "no_vehicle"),
                    "classification_calls": sum(row["calls"] for row in selected),
                    "all_one_to_one": all(row["one_to_one"] for row in selected),
                    "all_order_invariant": all(row["order_invariant"] for row in selected),
                })

    expected_metrics = {}
    for config in CONFIGS:
        expected_metrics[config] = {}
        for count in (1, 2, 3):
            independent = next(row for row in group_rows
                               if (row["config"], row["max_objects"], row["group"]) == (config, count, "independent"))
            park = next(row for row in group_rows
                        if (row["config"], row["max_objects"], row["group"]) == (config, count, "park_walkway"))
            road = next(row for row in group_rows
                        if (row["config"], row["max_objects"], row["group"]) == (config, count, "road_no_vehicle"))
            expected_metrics[config][count] = {
                "independent_annotations_14": independent["annotations"] == 14,
                "independent_geometry": independent["matched"] == (3, 5, 6)[count - 1],
                "independent_correct": independent["correct"] == ((2, 4, 5) if config == "production_night" else (3, 5, 6))[count - 1],
                "independent_correct_frames": independent["correct_vehicle_frames"] == ((2, 3, 3) if config == "production_night" else (3, 4, 4))[count - 1],
                "independent_classification_calls": independent["classification_calls"] == (8, 11, 13)[count - 1],
                "park_false_negative_frames": park["false_negative_frames"] == 2,
                "park_false_positive_boxes": park["false_positive_boxes"] == (2, 4, 5)[count - 1],
                "road_no_false_negative_frames": road["false_negative_frames"] == 0,
                "road_no_false_positive_boxes": road["false_positive_boxes"] == 0,
            }
    development_correct = {
        config: [next(row["correct"] for row in group_rows
                      if (row["config"], row["max_objects"], row["group"]) == (config, count, "development"))
                 for count in (1, 2, 3)] for config in CONFIGS
    }
    metric_checks = {
        "expected_metrics": expected_metrics,
        "development_correct": development_correct,
        "development_correct_as_expected": development_correct == {"production_night": [1, 1, 1], "normal_aerial": [1, 2, 2]},
        "one_to_one_all_images": all(row["one_to_one"] for row in image_rows),
        "annotation_order_invariant": all(row["order_invariant"] for row in image_rows),
        "target_rows_222": len(target_rows) == 222,
    }
    checks = {**input_checks,
              "expected_108_rows_exact": expected_reproduction["all_108_rows_exact"],
              "expected_metrics": all(all(item.values()) for item in expected_metrics.values()),
              "development_correct_as_expected": metric_checks["development_correct_as_expected"],
              "one_to_one_all_images": metric_checks["one_to_one_all_images"],
              "annotation_order_invariant": metric_checks["annotation_order_invariant"],
              "target_rows_222": metric_checks["target_rows_222"]}

    # 只使用相近亮度的已接受车辆帧检查默认单框损失，不新增扫描。
    positive_frames = [frame for frame in frames if frame["reviewed_vehicle_status"] == "vehicle"]
    reference_luma = np.mean([float(frame["mean_luma"]) for frame in frames if frame["official_sequence_id"] == "N04043"])
    similar = sorted(positive_frames, key=lambda frame: abs(float(frame["mean_luma"]) - reference_luma))[:2]
    comparison_rows, similar_target_rows = [], []
    similar_images = {frame["image_id"] for frame in similar}
    for config in CONFIGS:
        single_correct = sum(row["correct"] for row in image_rows
                             if row["config"] == config and row["max_objects"] == 1 and row["image"] in similar_images)
        three_matches = {(row["image"], row["annotation_id"]): row for row in target_rows
                         if row["config"] == config and row["max_objects"] == 3 and row["image"] in similar_images}
        for count in (1, 2, 3):
            selected = [row for row in image_rows if (row["config"], row["max_objects"]) == (config, count)
                        and row["image"] in similar_images]
            correct = sum(row["correct"] for row in selected)
            comparison_rows.append({
                "config": config, "max_objects": count,
                "reference_negative_mean_luma": reference_luma,
                "images": ";".join(sorted({row["image"] for row in selected})),
                "image_mean_luma": ";".join(f"{frame['image_id']}:{frame['mean_luma']}" for frame in similar),
                "annotations": sum(row["annotations"] for row in selected),
                "matched": sum(row["matched"] for row in selected), "correct": correct,
                "additional_correct_vs_single": correct - single_correct,
                "correct_vehicle_frames": sum(row["correct"] > 0 for row in selected),
                "classification_calls": sum(row["calls"] for row in selected),
            })
            for target in target_rows:
                if target["config"] != config or target["max_objects"] != count or target["image"] not in similar_images:
                    continue
                three = three_matches[(target["image"], target["annotation_id"])]
                similar_target_rows.append({
                    "config": config, "max_objects": count, "image": target["image"],
                    "annotation_id": target["annotation_id"], "truth_crop_mean_luma": target["truth_crop_mean_luma"],
                    "selected": target["selected"], "selected_and_correct": target["selected_and_correct"],
                    "output_id": target["output_id"], "iou": target["iou"],
                    "correct_with_three": three["selected_and_correct"],
                    "lost_by_default_single": int(count == 1 and three["selected_and_correct"] and not target["selected_and_correct"]),
                })

    model_files = {name: [str(path / "cifar_int8.h"), str(path / "cifar_quadrants.npz")]
                   for name, path in CONFIGS.items()}
    summary = {
        "all_passed": all(checks.values()), "checks": checks,
        "frames": len(frames), "sequences": len({row["official_sequence_id"] for row in frames}),
        "annotations": len(annotations), "image_rows": len(image_rows), "object_rows": len(object_rows),
        "target_rows": len(target_rows), "rejected_frames": [row["image_id"] for row in all_frames if not row["freeze_status"].startswith("frozen_")],
        "configs": {name: {"path": str(path), "files_sha256": {file: sha256(file) for file in model_files[name]}}
                    for name, path in CONFIGS.items()},
        "locator": str(LOCATOR), "locator_sha256": sha256(LOCATOR),
        "preparation_sha256": sha256(PACKAGE_ROOT / "02_验证与工具/tools/road_preparation.py"),
        "classifier_reference": "image_reference(config, True): CIFAR int8 reference with quadrant/refiner head",
        "single_box_api": "RoadPreparation.prepare", "multi_box_api": "RoadPreparation.prepare_objects",
        "assignment": "evaluate_multi_object.match_outputs -> vehicle_matching.assign_unique; one output owns at most one annotation",
        "matching_threshold_iou": .50,
        "expected_reproduction": expected_reproduction,
        "metric_checks": metric_checks,
        "development_correct": development_correct,
        "similar_brightness_comparison": comparison_rows,
        "similar_brightness_targets": similar_target_rows,
        "false_positive_boxes": false_positive_rows,
        "adoption_decision": {
            "max_objects": 1,
            "reason": "三框在独立有车图上多认对车辆，但N04043两张步道负图仍各帧误报，错误框由2增至5；正式入口继续默认单框。",
            "development_and_independent_denominators_separate": True,
            "road_negative_denominator": "仅N04042三帧，N04014和N04043是园区步道，不计道路负序列。",
            "independent_gaps": ["没有独立道路负序列", "没有卡车标注", "没有公交车标注", "只有8帧，不能估计跨场景稳定性"],
            "future_rule_use": "本序列已查看；若用它决定规则或阈值，下一次独立验收必须使用此前未查看的新序列。",
        },
    }
    write_csv(out / "per_image.csv", image_rows, IMAGE_FIELDS + ["one_to_one", "order_invariant"])
    write_csv(out / "per_object.csv", object_rows)
    write_csv(out / "per_target.csv", target_rows)
    write_csv(out / "per_sequence.csv", sequence_rows)
    write_csv(out / "group_summary.csv", group_rows)
    write_csv(out / "N04043_false_positive_boxes.csv", false_positive_rows,
              list(false_positive_rows[0]) if false_positive_rows else [])
    write_csv(out / "similar_brightness_comparison.csv", comparison_rows)
    write_csv(out / "similar_brightness_targets.csv", similar_target_rows)
    write_json(out / "summary.json", summary)

    lines = ["# 第15天冻结夜间样本评估", "",
             f"接受 {len(frames)} 帧、{len(annotations)} 个标注，排除 {len(summary['rejected_frames'])} 张拒绝帧；未重新扫描已核对片段。", "",
             "## 核对", "",
             f"- 108行逐字段与行序一致：{expected_reproduction['all_108_rows_exact']}，差异 {len(differences)}。",
             f"- 每个输出至多归一个标注、标注顺序不变：{metric_checks['one_to_one_all_images']}、{metric_checks['annotation_order_invariant']}。",
             f"- 生产夜间档独立部分几何匹配 3/5/6，分对 2/4/5；普通航拍档分对 3/5/6。",
             f"- N04043 两张步道负图各档均 2/2 帧误报，错误框为 2/4/5；独立部分分类次数为 8/11/13。",
             f"- N04042 三帧道路负图各档三个设置均无最终报车；开发分对生产夜间 1/1/1，普通航拍 1/2/2，分母 23。", "",
             "## 采用决定", "",
             "正式入口继续默认单框。三框增加独立车辆覆盖，同时在两个已确认无车的步道画面增加错误车辆框，现有独立样本没有道路负序列或卡车标注，不能据此升级默认值。", "",
             "## 相近亮度车辆检查", "",
             f"N04043 两帧平均亮度 {reference_luma:.3f}。已有车辆帧中最近的是 N09001_1000（14.255）和 N09001_2000（15.893），共8个汽车标注。",
             "| 分类器 | 单框分对 | 双框分对 | 三框分对 | 单框分类次数 | 三框分类次数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for config in CONFIGS:
        items = [row for row in comparison_rows if row["config"] == config]
        lines.append(f"| {config} | {items[0]['correct']}/8 | {items[1]['correct']}/8 | {items[2]['correct']}/8 | "
                     f"{items[0]['classification_calls']} | {items[2]['classification_calls']} |")
    lines += ["", "这里用整帧平均亮度挑选现有车辆帧，不是候选裁剪亮度的严格配对。两档在三框时均比单框多分对2辆；默认单框会漏掉这2辆，但三框在N04043合计多报3个错误框。逐标注差异见 similar_brightness_targets.csv。", "",
             "## 产物", "",
             "- per_image.csv：108行逐图结果，与交付CSV字段一致，另有一对一和顺序检查列。",
             "- per_object.csv：每次分类的取景框、置信度、十类整数分数、报车决定和唯一归属。",
             "- per_target.csv：222行逐标注结果，包括未选中和车型分错。",
             "- per_sequence.csv：逐序列结果；group_summary.csv：开发、独立、道路无车、园区步道四组。",
             "- N04043_false_positive_boxes.csv 与 ../night_sequences/N04043_false_positives/：原图坐标、带框原图和候选裁剪。",
             "- expected_reproduction.json、summary.json：完整检查与采用决定。", "",
             "## 复跑", "", "```powershell",
             "python results/bench/night_road_next10/day15_release/scoring/evaluate_frozen_night.py",
             "```", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"all_passed": summary["all_passed"], "checks": checks,
                      "expected_reproduction": expected_reproduction,
                      "development_correct": development_correct, "out": str(out)}, ensure_ascii=False, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
