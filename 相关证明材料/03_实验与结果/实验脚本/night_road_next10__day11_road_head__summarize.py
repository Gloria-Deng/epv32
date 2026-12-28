#!/usr/bin/env python3
"""Create compact road, retained-source, crop and decision tables."""
from __future__ import annotations

import json
from pathlib import Path

from run_experiment import HERE, read_csv, write_csv, write_json

METHODS = ("formal_ten", "bias10", "road_small", "road_force", "old_vehicle_head")
ROAD_SETS = ("road_dev", "road_dev_mio", "road_dev_traffic", "road_holdout", "road_holdout_mio",
             "road_holdout_traffic", "other_dev", "other_dev_other_vehicle", "other_dev_nonvehicle_crop",
             "other_holdout", "other_holdout_other_vehicle", "other_holdout_nonvehicle_crop")
RETAINED = ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test",
            "open_images_validation", "cinic10_imagenet")


def main():
    metrics = read_csv(HERE / "metrics.csv")
    road = [r for r in metrics if r["dataset"] in ROAD_SETS and r["method"] in METHODS]
    retained = [r for r in metrics if r["dataset"] in RETAINED and r["method"] in METHODS]
    crops = read_csv(HERE / "crop_metrics.csv")
    write_csv(HERE / "road_summary.csv", road)
    write_csv(HERE / "retained_summary.csv", retained)
    write_csv(HERE / "crop_summary.csv", crops)
    resources = json.loads((HERE / "resources.json").read_text(encoding="utf-8"))
    fit = json.loads((HERE / "fit_summary.json").read_text(encoding="utf-8"))
    teacher = read_csv(HERE / "teacher32.csv") if (HERE / "teacher32.csv").is_file() else []
    crop_teacher = read_csv(HERE / "crop_teacher32.csv") if (HERE / "crop_teacher32.csv").is_file() else []
    decision = {
        "adopt_road_head": False,
        "keep_generic_ten_class": True,
        "reasons": [
            "road_small improves manual/holdout vehicle recognition but increases vehicle false positives on other/non-vehicle crops",
            "on actual detector-selected crops road_small is below the existing vehicle head and the always-car reference",
            "confirmed no-vehicle photographs are unavailable, so the required false-trigger denominator is missing",
            "no independent final night group is available"
        ],
        "bias10_status": "keep as a low-cost road-only research candidate; do not adopt",
        "road_small_status": "do not adopt; best small correction with fallback but false positives remain",
        "road_force_status": "do not adopt; higher coverage with still higher false positives",
        "teacher_student_status": "offline comparison only; no teacher-guided student trained",
        "old_vehicle_head": {"direct_readout_available": True, "existing_selective_rule_night_development_triggered": 0,
                             "existing_selective_rule_night_development_frames": 44,
                             "threshold_retuning_not_a_new_scheme": True},
        "generic_integer_scores": "unchanged; 49,255 per-sample rows exported with all ten scores",
        "no_vehicle_confirmed": {"available": False, "images": 0, "false_trigger_rate": None,
                                 "note": "background crops are not confirmed no-vehicle photographs"},
        "resources": resources,
        "fit": fit,
        "teacher32": teacher,
        "crop_teacher32": crop_teacher,
    }
    write_json(HERE / "decision.json", decision)
    print(f"road rows={len(road)} retained rows={len(retained)} crop rows={len(crops)}")


if __name__ == "__main__":
    main()
