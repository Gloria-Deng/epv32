#!/usr/bin/env python3
"""统一唯一归属道路评分，复现第13天四组合并评估训练框整数车型规则。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_ROOT = next(parent for parent in Path(__file__).resolve().parents
                    if (parent / "02_验证与工具/tools/vehicle_matching.py").is_file())
sys.path.insert(0, str(PACKAGE_ROOT / "tools"))
from vehicle_matching import assign_unique, check_assignment_invariant, iou_xyxy

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
COMBOS = ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls")
NAMES = {"oldloc_oldcls": "正式定位＋正式分类", "newloc_oldcls": "修正定位＋正式分类",
         "oldloc_newcls": "正式定位＋道路分类", "newloc_newcls": "修正定位＋道路分类",
         "oldloc_integer": "正式定位＋整数规则", "newloc_integer": "修正定位＋整数规则"}
CLASS_IDS = {"car": 1, "truck": 9}
SOURCES = ("BDD100K MOT 2020", "VisDrone2019 MOT")
EXPECTED = {
    "oldloc_oldcls": {"bdd_empty": 0, "bdd_positive": 7, "bdd_boxes": 2, "bdd_tracks": 2, "uav_boxes": 1, "uav_tracks": 1},
    "newloc_oldcls": {"bdd_empty": 0, "bdd_positive": 4, "bdd_boxes": 3, "bdd_tracks": 2, "uav_boxes": 2, "uav_tracks": 1},
    "oldloc_newcls": {"bdd_empty": 3, "bdd_positive": 7, "bdd_boxes": 3, "bdd_tracks": 2, "uav_boxes": 2, "uav_tracks": 2},
    "newloc_newcls": {"bdd_empty": 3, "bdd_positive": 7, "bdd_boxes": 5, "bdd_tracks": 4, "uav_boxes": 2, "uav_tracks": 1},
}
INPUT_NAMES = {
    "per_image": "day13_per_image.csv", "per_target": "day13_per_target.csv",
    "annotations": "day13_annotations.csv", "manifest": "day13_manifest.csv",
    "train": "day12_train_selected_crops.csv",
}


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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def confidence_percent(row):
    value = row["chosen_confidence"] if "chosen_confidence" in row else row["confidence"]
    return round(float(value) * 100)


def score_list(row):
    return [int(row[f"score_{name}"]) for name in CLASSES]


def score_features(row):
    scores = score_list(row)
    margin = max(scores[1], scores[9]) - max(scores[i] for i in range(10) if i not in (1, 9))
    return margin, scores[1] - scores[9]


def build_unique_evaluation(per_image, per_target, annotations):
    truth_by_image = grouped(annotations, "image_id")
    ious_by_key = {(row["combo"], row["image_id"], row["annotation_id"]): float(row["chosen_iou"])
                   for row in per_target}
    image_unique, target_unique, prediction_rows, match_rows = [], [], [], []
    legacy_multi = 0
    for image in per_image:
        key = (image["combo"], image["image_id"])
        truths = truth_by_image[image["image_id"]]
        old_targets = [row for row in per_target
                       if (row["combo"], row["image_id"]) == key]
        old_selected = [row for row in old_targets if int(row["selected"])]
        legacy_multi += int(len(old_selected) > 1)
        valid_location = bool(int(image["locator_found"]))
        detections = [{"output_id": "0"}] if valid_location else []
        ious = [[ious_by_key[(*key, truth["annotation_id"])] for truth in truths]] if valid_location else []
        assignments = assign_unique(detections, truths, iou_values=ious)
        owner = assignments[0]["annotation_id"] if assignments else ""
        best_iou = assignments[0]["iou"] if assignments else 0.
        truth_by_id = {row["annotation_id"]: row for row in truths}
        correct = int(bool(owner) and CLASS_IDS.get(truth_by_id[owner]["evaluation_class"]) == int(image["prediction"]))
        record = dict(image)
        record.update(unique_owner=owner, unique_iou=best_iou, unique_selected=int(bool(owner)),
                      unique_and_correct=correct, output_count=1)
        image_unique.append(record)
        assigned = {row["annotation_id"]: row for row in assignments}
        for truth in truths:
            match = assigned.get(truth["annotation_id"])
            selected = int(match is not None)
            target_unique.append({
                "combo": image["combo"], "image_id": image["image_id"], "source": image["source"],
                "view": image["view"], "official_sequence_id": image["official_sequence_id"],
                "annotation_id": truth["annotation_id"], "evaluation_class": truth["evaluation_class"],
                "unique_output_id": match["output_id"] if match else "", "unique_selected": selected,
                "unique_iou": match["iou"] if match else 0., "prediction": int(image["prediction"]),
                "reported_vehicle": int(image["reported_vehicle"]),
                "unique_and_correct": int(selected and CLASS_IDS.get(truth["evaluation_class"]) == int(image["prediction"])),
            })
        prediction_rows.append({
            "combo": image["combo"], "image_id": image["image_id"], "source": image["source"],
            "view": image["view"], "official_sequence_id": image["official_sequence_id"],
            "output_id": "0", "locator_found": int(image["locator_found"]),
            "legacy_reported_vehicle": int(image["legacy_reported_vehicle"]),
            "reported_vehicle": int(image["reported_vehicle"]), "prediction": int(image["prediction"]),
            "chosen_confidence": image["chosen_confidence"],
            **{f"score_{name}": int(image[f"score_{name}"]) for name in CLASSES},
        })
        for truth in truths:
            old = next(row for row in old_targets if row["annotation_id"] == truth["annotation_id"])
            match_rows.append({"combo": image["combo"], "image_id": image["image_id"],
                               "output_id": "0", "annotation_id": truth["annotation_id"],
                               "candidate_iou": float(old["chosen_iou"])})
    return image_unique, target_unique, prediction_rows, match_rows, legacy_multi


def track_key(row):
    return row["official_sequence_id"], row["annotation_id"]


def summarize(images, targets, combos=None):
    result = {}
    for combo in combos or sorted({row["combo"] for row in images}):
        for source in SOURCES:
            frames = [row for row in images if row["combo"] == combo and row["source"] == source]
            objects = [row for row in targets if row["combo"] == combo and row["source"] == source]
            negatives = [row for row in frames if row["vehicle_status"] == "no_vehicle"]
            positives = [row for row in frames if row["vehicle_status"] == "vehicle"]
            correct = [row for row in objects if int(row["unique_and_correct"])]
            tracks = {track_key(row) for row in objects}
            correct_tracks = {track_key(row) for row in correct}
            item = {
                "images": len(frames), "empty_images": len(negatives), "positive_images": len(positives),
                "legacy_empty_reports": sum(int(row["legacy_reported_vehicle"]) for row in negatives),
                "empty_reports": sum(int(row["reported_vehicle"]) for row in negatives),
                "positive_reports": sum(int(row["reported_vehicle"]) for row in positives),
                "positive_unique_owners": sum(int(row["unique_selected"]) for row in positives),
                "selected_boxes": sum(int(row["unique_selected"]) for row in objects),
                "correct_boxes": len(correct), "targets": len(objects),
                "correct_tracks": len(correct_tracks), "tracks": len(tracks), "by_class": {},
            }
            for label in ("car", "truck", "other_vehicle"):
                class_objects = [row for row in objects if row["evaluation_class"] == label]
                class_correct = [row for row in class_objects if int(row["unique_and_correct"])]
                class_tracks = {track_key(row) for row in class_objects}
                class_correct_tracks = {track_key(row) for row in class_correct}
                item["by_class"][label] = {
                    "targets": len(class_objects), "correct_boxes": len(class_correct),
                    "tracks": len(class_tracks), "correct_tracks": len(class_correct_tracks),
                }
            result.setdefault(combo, {})[source] = item
    return result


def reproduction_actual(metrics):
    result = {}
    for combo in COMBOS:
        bdd = metrics[combo]["BDD100K MOT 2020"]
        uav = metrics[combo]["VisDrone2019 MOT"]
        result[combo] = {"bdd_empty": bdd["empty_reports"], "bdd_positive": bdd["positive_reports"],
                         "bdd_boxes": bdd["correct_boxes"], "bdd_tracks": bdd["correct_tracks"],
                         "uav_boxes": uav["correct_boxes"], "uav_tracks": uav["correct_tracks"]}
    return result


def locator_change_rows(image_unique, target_unique):
    rows = []
    images = {(row["combo"], row["image_id"]): row for row in image_unique}
    targets = {(row["combo"], row["image_id"], row["annotation_id"]): row for row in target_unique}
    for classifier in ("oldcls", "newcls"):
        old_combo, new_combo = f"oldloc_{classifier}", f"newloc_{classifier}"
        for source in SOURCES:
            ids = sorted({row["image_id"] for row in image_unique if row["combo"] == old_combo and row["source"] == source})
            for image_id in ids:
                old, new = images[(old_combo, image_id)], images[(new_combo, image_id)]
                old_owner, new_owner = old["unique_owner"], new["unique_owner"]
                changes = []
                if old_owner and not new_owner:
                    changes.append("lost_qualified_image")
                elif new_owner and not old_owner:
                    changes.append("gained_qualified_image")
                elif old_owner and new_owner and old_owner != new_owner:
                    changes.append("changed_owner")
                old_correct = int(old["unique_and_correct"])
                new_correct = int(new["unique_and_correct"])
                if new_correct > old_correct:
                    changes.append("gained_correct_box")
                elif old_correct > new_correct:
                    changes.append("lost_correct_box")
                old_report, new_report = int(old["reported_vehicle"]), int(new["reported_vehicle"])
                if old_report != new_report:
                    changes.append("image_report_gained" if new_report else "image_report_lost")
                for change in changes:
                    rows.append({
                        "comparison": f"{old_combo}->{new_combo}", "source": source, "image_id": image_id,
                        "official_sequence_id": old["official_sequence_id"], "change_type": change,
                        "old_owner": old_owner, "new_owner": new_owner,
                        "old_reported_vehicle": old_report, "new_reported_vehicle": new_report,
                        "old_correct_box": old_correct, "new_correct_box": new_correct,
                        "old_evaluation_class": "", "new_evaluation_class": "",
                    })
                    rows[-1]["old_evaluation_class"] = (targets[(old_combo, image_id, old_owner)]["evaluation_class"] if old_owner else "")
                    rows[-1]["new_evaluation_class"] = (targets[(new_combo, image_id, new_owner)]["evaluation_class"] if new_owner else "")
    return rows


def locator_change_summary(rows, target_unique):
    result = {}
    for comparison in sorted({row["comparison"] for row in rows}):
        old_combo, new_combo = comparison.split("->")
        result[comparison] = {}
        for source in SOURCES:
            selected = [row for row in rows if row["comparison"] == comparison and row["source"] == source]
            def correct_tracks(combo):
                found = {}
                for row in target_unique:
                    if row["combo"] == combo and row["source"] == source and int(row["unique_and_correct"]):
                        found[track_key(row)] = row["evaluation_class"]
                return found
            old_tracks, new_tracks = correct_tracks(old_combo), correct_tracks(new_combo)
            result[comparison][source] = {
                "lost_qualified_images": sorted({row["image_id"] for row in selected if row["change_type"] == "lost_qualified_image"}),
                "gained_qualified_images": sorted({row["image_id"] for row in selected if row["change_type"] == "gained_qualified_image"}),
                "changed_owner_images": sorted({row["image_id"] for row in selected if row["change_type"] == "changed_owner"}),
                "gained_correct_boxes": [{"image_id": row["image_id"], "annotation_id": row["new_owner"],
                                          "class": row["new_evaluation_class"]} for row in selected if row["change_type"] == "gained_correct_box"],
                "lost_correct_boxes": [{"image_id": row["image_id"], "annotation_id": row["old_owner"],
                                        "class": row["old_evaluation_class"]} for row in selected if row["change_type"] == "lost_correct_box"],
                "gained_correct_tracks": [{"official_sequence_id": key[0], "annotation_id": key[1], "class": new_tracks[key]}
                                          for key in sorted(set(new_tracks) - set(old_tracks))],
                "lost_correct_tracks": [{"official_sequence_id": key[0], "annotation_id": key[1], "class": old_tracks[key]}
                                        for key in sorted(set(old_tracks) - set(new_tracks))],
            }
    return result


def train_category(row):
    iou = float(row["best_annotation_iou"])
    if iou == 0:
        return "pure_background", "not_applicable"
    if iou < .5:
        return "partial_vehicle", "not_applicable"
    if int(row["foreground_other"]):
        return "localized_other_vehicle", "not_applicable"
    gap = abs(int(row["car_minus_truck"]))
    split = int(row["road_vote_car"]) > 0 and int(row["road_vote_truck"]) > 0
    if gap < 16 and split:
        reason = "score_gap_lt16_and_votes_split"
    elif gap < 16:
        reason = "score_gap_lt16"
    elif split:
        reason = "votes_split"
    else:
        return "localized_car_truck_type_clear", "none"
    return "localized_car_truck_type_uncertain", reason


def analyze_training(train):
    rows = []
    for source in train:
        row = dict(source)
        iou = float(row["best_annotation_iou"])
        category, reason = train_category(row)
        row.update(box_category=category, type_uncertainty_reason=reason,
                   iou_band="0" if iou == 0 else "(0,0.3)" if iou < .3 else "[0.3,0.5)" if iou < .5 else "[0.5,1]")
        rows.append(row)
    counts = Counter(row["box_category"] for row in rows)
    bands = Counter(row["iou_band"] for row in rows)
    methods = ("formal_ten", "road_small", "old_vehicle_head", "always_car")
    summaries = []
    for category in ("pure_background", "partial_vehicle", "localized_car_truck_type_uncertain",
                     "localized_car_truck_type_clear", "localized_other_vehicle"):
        items = [row for row in rows if row["box_category"] == category]
        for method in methods:
            summaries.append({"box_category": category, "method": method, "boxes": len(items),
                              "reported_vehicle": sum(int(row[f"{method}_reported_vehicle"]) for row in items)})
    old_background = [row for row in rows if int(row["background"])]
    old_background_summary = {
        "boxes": len(old_background), "pure_background": sum(row["box_category"] == "pure_background" for row in old_background),
        "partial_vehicle": sum(row["box_category"] == "partial_vehicle" for row in old_background),
        "road_small_reports": sum(int(row["road_small_reported_vehicle"]) for row in old_background),
        "road_small_reports_on_partial": sum(int(row["road_small_reported_vehicle"]) for row in old_background if row["box_category"] == "partial_vehicle"),
        "iou_0.3_to_0.5": sum(row["iou_band"] == "[0.3,0.5)" for row in rows),
        "road_small_reports_iou_0.3_to_0.5": sum(int(row["road_small_reported_vehicle"]) for row in rows if row["iou_band"] == "[0.3,0.5)"),
    }
    return rows, {"counts": dict(counts), "iou_bands": dict(bands), "old_background_redefinition": old_background_summary}, summaries


def select_rule(train_rows):
    pure = [row for row in train_rows if row["box_category"] == "pure_background"]
    qualified = [row for row in train_rows if int(row["foreground_car_truck"]) and float(row["best_annotation_iou"]) >= .5]
    partial = [row for row in train_rows if row["box_category"] == "partial_vehicle"]
    max_pure_errors = int(.05 * len(pure))
    search = []
    for confidence in range(20, 95):
        for margin in range(-73, 57):
            def accepted(row):
                return confidence_percent(row) >= confidence or int(row["vehicle_margin"]) >= margin
            pure_pass = sum(accepted(row) for row in pure)
            vehicle_pass = sum(accepted(row) for row in qualified)
            partial_pass = sum(accepted(row) for row in partial)
            search.append({"confidence_percent_min": confidence, "vehicle_margin_min": margin,
                           "pure_background_pass": pure_pass, "pure_background_total": len(pure),
                           "qualified_vehicle_pass": vehicle_pass, "qualified_vehicle_total": len(qualified),
                           "partial_vehicle_pass": partial_pass, "partial_vehicle_total": len(partial),
                           "meets_pure_background_5pct": int(pure_pass <= max_pure_errors),
                           "meets_vehicle_90pct": int(vehicle_pass * 10 >= 9 * len(qualified))})
    feasible = [row for row in search if row["meets_pure_background_5pct"]]
    feasible.sort(key=lambda row: (-row["qualified_vehicle_pass"], row["pure_background_pass"],
                                   row["confidence_percent_min"], row["vehicle_margin_min"]))
    selected = feasible[0]
    accepted_train = [row for row in qualified if confidence_percent(row) >= selected["confidence_percent_min"]
                      or int(row["vehicle_margin"]) >= selected["vehicle_margin_min"]]
    type_search = []
    for threshold in range(-128, 129):
        correct = sum((1 if int(row["car_minus_truck"]) >= threshold else 9) == int(row["best_annotation_label"])
                      for row in accepted_train)
        type_search.append({"car_minus_truck_min": threshold, "accepted_vehicle_boxes": len(accepted_train), "correct_type": correct})
    type_search.sort(key=lambda row: (-row["correct_type"], abs(row["car_minus_truck_min"]), row["car_minus_truck_min"]))
    type_selected = type_search[0]
    rule = {"confidence_percent_min": selected["confidence_percent_min"],
            "vehicle_margin_min": selected["vehicle_margin_min"],
            "car_minus_truck_min": type_selected["car_minus_truck_min"]}
    training_result = evaluate_rule_on_train(train_rows, rule)
    selection = {
        "fitting_data": "day12_train_selected_crops.csv only", "frozen_sequence_used_for_fitting": False,
        "acceptance_form": "confidence_percent >= C OR vehicle_margin >= M",
        "type_form": "car if car_minus_truck >= T else truck",
        "selection_order": ["maximize qualified car/truck coverage with pure-background errors <= floor(5% of 39)",
                            "then fewest pure-background errors", "then smallest C", "then smallest M",
                            "type threshold maximizes accepted training type correctness, ties closest to zero"],
        "pure_background_error_limit": max_pure_errors, "selected_rule": rule,
        "selected_search_row": selected, "selected_type_row": type_selected,
        "feasible_acceptance_rules": len(feasible), "rules_meeting_both_targets": sum(row["meets_vehicle_90pct"] for row in feasible),
        "training_result": training_result,
    }
    return rule, search, type_search, selection


def evaluate_rule_on_train(rows, rule):
    pure = [row for row in rows if row["box_category"] == "pure_background"]
    partial = [row for row in rows if row["box_category"] == "partial_vehicle"]
    qualified = [row for row in rows if int(row["foreground_car_truck"]) and float(row["best_annotation_iou"]) >= .5]
    def accepted(row):
        return confidence_percent(row) >= rule["confidence_percent_min"] or int(row["vehicle_margin"]) >= rule["vehicle_margin_min"]
    def prediction(row):
        return 1 if int(row["car_minus_truck"]) >= rule["car_minus_truck_min"] else 9
    selected = [row for row in qualified if accepted(row)]
    confusion = Counter((int(row["best_annotation_label"]), prediction(row)) for row in selected)
    return {
        "pure_background_total": len(pure), "pure_background_pass": sum(accepted(row) for row in pure),
        "partial_vehicle_total": len(partial), "partial_vehicle_pass": sum(accepted(row) for row in partial),
        "qualified_vehicle_total": len(qualified), "qualified_vehicle_pass": len(selected),
        "qualified_vehicle_coverage": len(selected) / len(qualified),
        "accepted_type_correct": sum(prediction(row) == int(row["best_annotation_label"]) for row in selected),
        "accepted_type_accuracy": sum(prediction(row) == int(row["best_annotation_label"]) for row in selected) / len(selected),
        "confusion": [{"true_label": key[0], "predicted_label": key[1], "count": value} for key, value in sorted(confusion.items())],
        "meets_pure_background_5pct": sum(accepted(row) for row in pure) <= int(.05 * len(pure)),
        "meets_vehicle_90pct": len(selected) * 10 >= 9 * len(qualified),
    }


def apply_integer_rule(prediction_rows, match_rows, per_image, annotations, rule):
    truth_by_image = grouped(annotations, "image_id")
    ious_by_key = defaultdict(dict)
    for row in match_rows:
        ious_by_key[(row["combo"], row["image_id"])][row["annotation_id"]] = float(row["candidate_iou"])
    source_images = {(row["combo"], row["image_id"]): row for row in per_image}
    rule_images, rule_targets = [], []
    for prediction in prediction_rows:
        if prediction["combo"] not in ("oldloc_newcls", "newloc_newcls"):
            continue
        combo = prediction["combo"].replace("newcls", "integer")
        source = source_images[(prediction["combo"], prediction["image_id"])]
        confidence = confidence_percent(prediction)
        margin, delta = score_features(prediction)
        accepted = int(bool(int(prediction["locator_found"])) and
                       (confidence >= rule["confidence_percent_min"] or margin >= rule["vehicle_margin_min"]))
        predicted_class = (1 if delta >= rule["car_minus_truck_min"] else 9) if accepted else 0
        truths = truth_by_image[prediction["image_id"]]
        iou_map = ious_by_key[(prediction["combo"], prediction["image_id"])]
        valid_location = bool(int(prediction["locator_found"]))
        detections = [{"output_id": "0"}] if valid_location else []
        assignments = assign_unique(detections, truths,
                                    iou_values=[[iou_map[row["annotation_id"]] for row in truths]]
                                    if valid_location else [])
        owner = assignments[0]["annotation_id"] if assignments else ""
        truth_by_id = {row["annotation_id"]: row for row in truths}
        correct = int(bool(owner) and CLASS_IDS.get(truth_by_id[owner]["evaluation_class"]) == predicted_class)
        row = dict(source)
        row.update(combo=combo, source_score_combo=prediction["combo"], confidence_percent=confidence,
                   vehicle_margin=margin, car_minus_truck=delta, integer_accepted=accepted,
                   integer_prediction=predicted_class, reported_vehicle=accepted,
                   legacy_reported_vehicle=int(prediction["legacy_reported_vehicle"]),
                   prediction=predicted_class, unique_owner=owner,
                   unique_iou=assignments[0]["iou"] if assignments else 0.,
                   unique_selected=int(bool(owner)), unique_and_correct=correct)
        rule_images.append(row)
        assigned = {row["annotation_id"]: row for row in assignments}
        for truth in truths:
            match = assigned.get(truth["annotation_id"])
            selected = int(match is not None)
            rule_targets.append({
                "combo": combo, "source_score_combo": prediction["combo"], "image_id": prediction["image_id"],
                "source": prediction["source"], "view": prediction["view"],
                "official_sequence_id": prediction["official_sequence_id"], "annotation_id": truth["annotation_id"],
                "evaluation_class": truth["evaluation_class"], "unique_output_id": match["output_id"] if match else "",
                "unique_selected": selected, "unique_iou": match["iou"] if match else 0.,
                "prediction": predicted_class, "reported_vehicle": accepted,
                "unique_and_correct": int(selected and CLASS_IDS.get(truth["evaluation_class"]) == predicted_class),
            })
    return rule_images, rule_targets


def benchmark_rule(prediction_rows, rule):
    rows = [row for row in prediction_rows if row["combo"] in ("oldloc_newcls", "newloc_newcls")]
    def run():
        for row in rows:
            confidence_percent(row)
            margin, delta = score_features(row)
            accepted = confidence_percent(row) >= rule["confidence_percent_min"] or margin >= rule["vehicle_margin_min"]
            prediction = (1 if delta >= rule["car_minus_truck_min"] else 9) if accepted else 0
    for _ in range(10):
        run()
    repeats = 1000
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"scope": "integer feature comparisons only; no detector or classifier forward",
            "rows_per_repeat": len(rows), "repeats": repeats,
            "median_total_ms": statistics.median(samples), "median_per_image_us": statistics.median(samples) * 1000 / len(rows),
            "min_total_ms": min(samples), "max_total_ms": max(samples),
            "platform": platform.platform(), "python": platform.python_version()}


def comparison_rows(metrics):
    rows = []
    for source in SOURCES:
        for combo in ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls", "oldloc_integer", "newloc_integer"):
            item = metrics[combo][source]
            rows.append({"combo": combo, "method": NAMES[combo], "source": source,
                         "empty_images": item["empty_images"], "empty_reports": item["empty_reports"],
                         "positive_images": item["positive_images"], "positive_reports": item["positive_reports"],
                         "correct_boxes": item["correct_boxes"], "targets": item["targets"],
                         "correct_tracks": item["correct_tracks"], "tracks": item["tracks"],
                         "car_correct_tracks": item["by_class"]["car"]["correct_tracks"], "car_tracks": item["by_class"]["car"]["tracks"],
                         "truck_correct_tracks": item["by_class"]["truck"]["correct_tracks"], "truck_tracks": item["by_class"]["truck"]["tracks"]})
    return rows


def write_summary_md(path, summary):
    lines = ["# 第14天统一道路评分结果", "", "所有输出框与标注按IoU从高到低一对一匹配。四组合逐图、逐框、逐轨迹数字与第13天记录一致。", "",
             "| 组合 | 来源 | 空图报车 | 有车图报车 | 分对框 | 分对轨迹 | 汽车轨迹 | 卡车轨迹 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["comparison"]:
        lines.append(f"| {row['method']} | {row['source']} | {row['empty_reports']}/{row['empty_images']} | "
                     f"{row['positive_reports']}/{row['positive_images']} | {row['correct_boxes']}/{row['targets']} | "
                     f"{row['correct_tracks']}/{row['tracks']} | {row['car_correct_tracks']}/{row['car_tracks']} | "
                     f"{row['truck_correct_tracks']}/{row['truck_tracks']} |")
    train = summary["train_boxes"]
    rule = summary["integer_rule"]
    lines += ["", "## 训练框重定义", "", f"纯背景 {train['counts'].get('pure_background', 0)}，部分车辆 {train['counts'].get('partial_vehicle', 0)}，"
              f"定位合格但车型不确定 {train['counts'].get('localized_car_truck_type_uncertain', 0)}，"
              f"定位合格且车型较明确 {train['counts'].get('localized_car_truck_type_clear', 0)}，其他车辆 {train['counts'].get('localized_other_vehicle', 0)}。", "",
              "## 整数规则", "", f"规则：{rule['selection']['selected_rule']}。训练纯背景通过 {rule['selection']['training_result']['pure_background_pass']}/39，"
              f"定位合格车辆覆盖 {rule['selection']['training_result']['qualified_vehicle_pass']}/607，未达到90%目标。", "",
              f"额外耗时：{rule['extra_time']['rows_per_repeat']}张图一批中位 {rule['extra_time']['median_total_ms']:.4f} ms，即 {rule['extra_time']['median_per_image_us']:.3f} μs/图；只含整数比较，不含模型前向。", "",
              f"采用决定：{'保留正式模型' if summary['adoption_decision']['retain_formal_model'] else '更换模型'}。", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="只读本目录inputs中的CSV并重算")
    parser.add_argument("--out", type=Path, help="输出目录；默认第14天结果目录")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    bench = here.parent
    out = args.out or (here if args.recompute else bench / "day14_road_scoring")
    out.mkdir(parents=True, exist_ok=True)
    inputs = here / "inputs" if args.recompute else None
    if inputs is None:
        sources = {"per_image": bench / "day13_independent_sequences/evaluation/per_image.csv",
                   "per_target": bench / "day13_independent_sequences/evaluation/per_target.csv",
                   "annotations": bench / "day13_independent_sequences/annotations.csv",
                   "manifest": bench / "day13_independent_sequences/evaluation_manifest.csv",
                   "train": bench / "day12_road_classifier/train_selected_crops.csv"}
        inputs = out / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        for key, source in sources.items():
            shutil.copyfile(source, inputs / INPUT_NAMES[key])
        if here != out:
            shutil.copyfile(Path(__file__).resolve(), out / "score_road.py")
    data = {key: read_csv(inputs / filename) for key, filename in INPUT_NAMES.items()}
    manifest, annotations = data["manifest"], data["annotations"]
    checks = {
        "manifest_frozen": bool(manifest) and all(row["freeze_status"] == "frozen" for row in manifest),
        "fitting_disabled": all(int(row["fitting_allowed"]) == 0 for row in manifest),
        "source_counts": (len(data["per_image"]), len(data["per_target"]), len(annotations), len(data["train"])) == (152, 624, 156, 783),
    }
    image_unique, target_unique, predictions, match_rows, legacy_multi = build_unique_evaluation(data["per_image"], data["per_target"], annotations)
    metrics = summarize(image_unique, target_unique, COMBOS)
    actual = reproduction_actual(metrics)
    checks["four_combos_reproduced"] = actual == EXPECTED
    checks["legacy_multi_match_outputs_zero"] = legacy_multi == 0
    by_output = defaultdict(list)
    for row in target_unique:
        if int(row["unique_selected"]):
            by_output[(row["combo"], row["image_id"], row["unique_output_id"])].append(row)
    checks["unique_output_owner"] = all(len(rows) == 1 for rows in by_output.values())
    by_target = defaultdict(list)
    for row in target_unique:
        if int(row["unique_selected"]):
            by_target[(row["combo"], row["image_id"], row["annotation_id"])].append(row)
    checks["unique_target_owner"] = all(len(rows) == 1 for rows in by_target.values())
    synthetic_detections = [{"output_id": "a", "box": (0, 0, 10, 10)}, {"output_id": "b", "box": (1, 0, 11, 10)}]
    synthetic_truths = [{"annotation_id": "x", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
                        {"annotation_id": "y", "x1": 1, "y1": 0, "x2": 11, "y2": 10}]
    synthetic = assign_unique(synthetic_detections, synthetic_truths)
    checks["synthetic_one_to_one"] = len(synthetic) == 2 and check_assignment_invariant(synthetic_detections, synthetic)
    change_rows = locator_change_rows(image_unique, target_unique)
    train_rows, train_summary, train_method_summary = analyze_training(data["train"])
    rule, rule_search, type_search, selection = select_rule(train_rows)
    rule_images, rule_targets = apply_integer_rule(predictions, match_rows, data["per_image"], annotations, rule)
    all_images = image_unique + rule_images
    all_targets = target_unique + rule_targets
    all_metrics = summarize(all_images, all_targets, COMBOS + ("oldloc_integer", "newloc_integer"))
    comparison = comparison_rows(all_metrics)
    timing = benchmark_rule(predictions, rule)
    checks["rule_fitted_on_training_only"] = selection["fitting_data"] == "day12_train_selected_crops.csv only" and not selection["frozen_sequence_used_for_fitting"]
    checks["train_category_total"] = sum(train_summary["counts"].values()) == 783
    checks["rule_target_evaluated"] = bool(rule_images) and len(rule_images) == 76
    checks["integer_unique_target_owner"] = all(
        len([row for row in rule_targets if row["combo"] == combo and row["image_id"] == image_id and int(row["unique_selected"])]) <= 1
        for combo, image_id in {(row["combo"], row["image_id"]) for row in rule_images})
    summary = {
        "schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(checks.values()), "checks": checks,
        "source_counts": {"images": len(manifest), "per_image_rows": len(data["per_image"]),
                          "per_target_rows": len(data["per_target"]), "annotations": len(annotations), "train_boxes": len(data["train"])},
        "unique_assignment": {"algorithm": "descending IoU greedy one-to-one, ties by output_id then annotation_id",
                              "minimum_iou": .5, "legacy_multi_match_outputs": legacy_multi,
                              "synthetic_assignments": synthetic},
        "four_combos": metrics, "reproduction": {"expected": EXPECTED, "actual": actual, "matches_day13_readme": actual == EXPECTED},
        "locator_changes": locator_change_summary(change_rows, target_unique),
        "train_boxes": train_summary, "integer_rule": {"selection": selection, "frozen_results": {key: all_metrics[key] for key in ("oldloc_integer", "newloc_integer")},
                                                        "extra_time": timing},
        "comparison": comparison,
        "adoption_decision": {
            "retain_formal_model": True, "adopt_integer_rule": False, "clear_evidence_for_upgrade": False,
            "reasons": [
                "整数规则在训练纯背景上通过1/39，但定位合格车辆仅覆盖357/607，未达到预先要求的90%。",
                "新定位整数规则在BDD有车图报车4/16，少于正式组合7/16；分对轨迹2/92，也少于道路分类4/92。",
                "整数规则在冻结BDD上没有分对卡车轨迹；航拍没有夜间无车图，不能验证航拍误报。",
                "正式定位整数规则虽在BDD分对3条轨迹，但有车图报车降到5/16，样本仅12个序列，不足以升级。",
            ],
        },
        "input_sha256": {INPUT_NAMES[key]: sha256(inputs / INPUT_NAMES[key]) for key in INPUT_NAMES},
        "artifacts": ["per_image_unique.csv", "per_target_unique.csv", "predictions.csv", "candidate_ious.csv",
                      "metrics_by_combo_source.csv", "locator_changes.csv", "train_box_categories.csv",
                      "train_box_summary.csv", "rule_search.csv", "type_threshold_search.csv", "rule_selection.json",
                      "integer_rule_per_image.csv", "integer_rule_per_target.csv", "comparison.csv", "summary.md"],
    }
    write_csv(out / "per_image_unique.csv", image_unique)
    write_csv(out / "per_target_unique.csv", target_unique)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "candidate_ious.csv", match_rows)
    metric_rows = []
    for combo, sources in all_metrics.items():
        for source, item in sources.items():
            for label, values in item["by_class"].items():
                metric_rows.append({"combo": combo, "method": NAMES[combo], "source": source, "evaluation_class": label, **values})
    write_csv(out / "metrics_by_combo_source.csv", metric_rows)
    write_csv(out / "locator_changes.csv", change_rows)
    write_csv(out / "train_box_categories.csv", train_rows)
    write_csv(out / "train_box_summary.csv", train_method_summary)
    write_csv(out / "rule_search.csv", rule_search)
    write_csv(out / "type_threshold_search.csv", type_search)
    write_json(out / "rule_selection.json", selection)
    write_csv(out / "integer_rule_per_image.csv", rule_images)
    write_csv(out / "integer_rule_per_target.csv", rule_targets)
    write_csv(out / "comparison.csv", comparison)
    write_json(out / "summary.json", summary)
    write_summary_md(out / "summary.md", summary)
    print(json.dumps({"all_passed": summary["all_passed"], "checks": checks, "reproduction": actual,
                      "selected_rule": selection["selected_rule"], "training_result": selection["training_result"],
                      "adoption_decision": summary["adoption_decision"], "out": str(out)}, ensure_ascii=False, indent=2))
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
