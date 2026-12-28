#!/usr/bin/env python3
"""Recompute task-5 counts and check fixed inputs against archived integer results."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from common import (BASE, CLASSES, DAY1, DAY6, DEV_TARGETS, DETECTOR, HERE, IOU_THRESHOLD,
                    MODELS, ORDINARY, VIEWS, grouped, read_csv, sha256, write_json)


def main():
    checks = {}
    predictions = read_csv(HERE / "predictions.csv")
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    inputs = read_csv(HERE / "crop_inputs.csv")
    train = read_csv(HERE / "train_detection_targets.csv")
    train_crops = read_csv(HERE / "train_crop_inputs.csv")
    checks["fixed_detector_sha256"] = sha256(DETECTOR) == "bb821407a85282d42be05e162c12d4142571068f423f42d8501d305dce9136f8"
    checks["fixed_formal_sha256"] = sha256(BASE / "cifar_int8.h") == "442c23ab4becdb48a8fe67fa1dd6f38236621e5b6a9566e91544c2428916ef7c"
    checks["fixed_ordinary_sha256"] = sha256(ORDINARY / "cifar_int8.h") == "0f13ae9e1f6e78cf05de83d9e87d39494b0eed1ce59dd13f2cf5280eb888475f"
    checks["dev_targets_182"] = len(inputs) == 182
    checks["train_frames_948"] = len(read_csv(HERE / "train_detection_frames.csv")) == 948
    checks["train_car_truck_4632"] = len(train) == len(train_crops) == 4632
    counts = Counter((row["source"], row["label"]) for row in train_crops)
    checks["train_source_class_counts"] = counts == Counter({("mio", "1"): 1855, ("mio", "9"): 1010,
                                                              ("traffic", "1"): 1101, ("traffic", "9"): 666})
    matched = [row for row in train if int(row["matched_iou_050"])]
    checks["train_errors_only_matched"] = len(matched) > 0 and all(float(row["iou"]) >= IOU_THRESHOLD for row in matched)
    checks["train_missed_explicit"] = any(not int(row["matched_iou_050"]) for row in train)
    residual_ids = {row["target_id"] for row in matched}
    checks["perturbations_from_train_only"] = all(row["perturbation_source_target"] in residual_ids for row in train_crops)
    checks["perturbed_dev_not_automatic"] = all(int(row["detector_auto_available"]) == int(row["archived_selected"]) for row in inputs)
    expected_available = {"manual_pixel_training": 182, "perturbed_train_error": 182,
                          "detector_matched": sum(int(row["detector_matched_available"]) for row in inputs),
                          "detector_auto": sum(int(row["detector_auto_available"]) for row in inputs)}
    checks["view_counts"] = all(sum(row["view"] == view for row in predictions) == count*len(MODELS)
                                for view, count in expected_available.items())
    checks["auto_78"] = expected_available["detector_auto"] == 78
    # The formal manual-box path must reproduce day-7's archived known-box scores.
    day7 = {row["target_id"]: row for row in read_csv(HERE.parent / "day7_combinations/known_box_classification.csv")
            if row["classifier"] == "oldcls"}
    manual_formal = {row["target_id"]: row for row in predictions if row["model"] == "formal" and row["view"] == "manual_pixel_training"}
    checks["manual_scores_match_day7"] = all(
        all(int(manual_formal[target_id][f"score_{name}"]) == int(row[f"score_{name}"]) for name in CLASSES)
        for target_id, row in day7.items())
    # The formal automatic path must reproduce the corrected epoch-2 archive exactly.
    archived = {row["target_id"]: row for row in read_csv(DEV_TARGETS) if int(row["selected"])}
    auto_formal = {row["target_id"]: row for row in predictions if row["model"] == "formal" and row["view"] == "detector_auto"}
    checks["auto_scores_match_epoch2"] = set(auto_formal) == set(archived) and all(
        all(int(auto_formal[target_id][f"score_{name}"]) == int(row[f"score_{name}"]) for name in CLASSES)
        for target_id, row in archived.items())
    mismatches = []
    for view in VIEWS:
        for model in MODELS:
            rows = [row for row in predictions if row["view"] == view and row["model"] == model]
            correct = sum(int(row["correct"]) for row in rows)
            other = sum(int(row["prediction"]) not in (1, 9) for row in rows)
            binary = sum(int(row["prediction"]) in (1, 9) and int(row["prediction"]) == int(row["label"]) for row in rows)
            item = summary["metrics"][view][model]
            if (correct, other, binary) != (item["correct"], item["other_eight"], item["car_truck_binary_correct"]):
                mismatches.append((view, model))
    checks["summary_recomputes"] = not mismatches
    training = json.loads((HERE / "perturbed/training_summary.json").read_text(encoding="utf-8"))
    checks["matched_training_budget"] = training["epochs"] == 3 and training["steps_per_epoch"] == 40
    checks["fixed_start"] = training["fixed"]["start"].endswith("vehicle_selected")
    retained = read_csv(HERE / "retained_summary.csv")
    expected_formal = {"cifar10": 5975, "cifar101": 948, "cifar102": 985, "stl10": 3846,
                       "coco": 104, "open_images_test": 218, "open_images_validation": 197, "cinic10_imagenet": 590}
    checks["retained_formal_reproduced"] = all(
        int(next(row["correct"] for row in retained if row["dataset"] == name and row["model"] == "formal")) == value
        for name, value in expected_formal.items())
    retained_regressions = [name for name, value in expected_formal.items() if
        int(next(row["correct"] for row in retained if row["dataset"] == name and row["model"] == "perturbed")) < value]
    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  view_counts=expected_available, train_matched=len(matched), train_missed=len(train)-len(matched),
                  summary_mismatches=mismatches)
    write_json(HERE / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
