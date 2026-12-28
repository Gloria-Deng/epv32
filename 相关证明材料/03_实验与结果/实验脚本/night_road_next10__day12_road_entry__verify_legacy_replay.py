#!/usr/bin/env python3
"""Verify that the day-12 located-output replay preserves every day-11 legacy result."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import road_decision
import road_preparation
import run_shared_inference
OLD = ROOT / "03_实验与结果/results/bench/night_road_next10/day11_road_entry/combinations_road_head"
NEW = HERE / "combinations_road_head"
DATASETS = (("dev", "dev"), ("bdd_final", "bdd_final15"), ("dronevehicle", "dronevehicle"), ("uavdt", "uavdt"))
REQUEST_KEYS = ("request_kind", "combo", "frame_id", "locator_found", "prediction", "chosen_cx", "chosen_cy",
                "chosen_w", "chosen_h", "chosen_confidence")
TARGET_KEYS = ("combo", "target_id", "with_suitable_candidate", "selected", "selected_and_correct",
               "selected_another", "returned_full_image", "prediction")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    result = {}
    for new_name, old_name in DATASETS:
        old_requests = read_csv(OLD / old_name / "requests.csv")
        new_requests = read_csv(NEW / new_name / "requests.csv")
        request_matches = sum(all(a[key] == b[key] for key in REQUEST_KEYS)
                              and b["legacy_reported_vehicle"] == a["reported_vehicle"]
                              for a, b in zip(old_requests, new_requests, strict=True))
        item = {"requests": len(new_requests), "request_matches": request_matches}
        old_targets_path, new_targets_path = OLD / old_name / "targets.csv", NEW / new_name / "targets.csv"
        if old_targets_path.exists():
            old_targets, new_targets = read_csv(old_targets_path), read_csv(new_targets_path)
            target_matches = sum(all(a[key] == b[key] for key in TARGET_KEYS)
                                 for a, b in zip(old_targets, new_targets, strict=True))
            item.update(targets=len(new_targets), target_matches=target_matches)
        result[new_name] = item
    datasets_result = dict(result)
    result["normal_entry_uses_same_decision"] = run_shared_inference.decide_road is road_decision.decide_road
    result["normal_entry_uses_same_preparation"] = run_shared_inference.RoadPreparation is road_preparation.RoadPreparation
    result["all_match"] = all(item["requests"] == item["request_matches"]
                              and item.get("targets", 0) == item.get("target_matches", 0)
                              for item in datasets_result.values()) and result["normal_entry_uses_same_decision"]
    output = HERE / "legacy_replay_verification.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
