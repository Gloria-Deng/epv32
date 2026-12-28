#!/usr/bin/env python3
"""Cross-check the day-12 road, chip, instruction and data outputs before packaging."""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY = ROOT / "03_实验与结果/results/bench/night_road_next10"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def main():
    road = load(DAY / "day12_road_entry/road_metrics.json")
    legacy = load(DAY / "day12_road_entry/legacy_replay_verification.json")
    chip = load(DAY / "day12_conv2_weight_buffer/verification.json")
    vreq = load(DAY / "day12_vreq4_relu/summary.json")
    classifier = load(DAY / "day12_road_classifier/verification.json")
    independent = load(DAY / "day12_independent_sequences/evaluation/run_complete.json")
    independent_verify = load(DAY / "day12_independent_sequences/evaluation/verification.json")
    examples = load(DAY / "day12_road_entry/examples.json")
    results = DAY / "day12_road_entry/combinations_road_head"
    counts = {
        "frames": sum(count_csv(results / name / "frames.csv") for name in ("dev", "bdd_final", "dronevehicle", "uavdt")),
        "requests": sum(count_csv(results / name / "requests.csv") for name in ("dev", "bdd_final", "dronevehicle", "uavdt")),
        "targets": sum(count_csv(results / name / "targets.csv") for name in ("dev", "uavdt")),
    }
    checks = {
        "road_expected_metrics": all(road["checks"].values()),
        "road_result_counts": counts == {"frames": 760, "requests": 1520, "targets": 928},
        "legacy_replay_all_match": legacy["all_match"],
        "shared_road_decision": legacy["normal_entry_uses_same_decision"],
        "chip_all_passed": chip["all_passed"],
        "chip_cycles": chip["checks"]["whole_34776"] and chip["checks"]["conv2_17395"],
        "vreq_default_19": vreq["default"]["instructions_seen"] == 19,
        "vreq_production_256": vreq["production"]["vreq4_relu_dynamic_rtl"] == 256
                               and vreq["production"]["vreq4_relu_dynamic_iss"] == 256
                               and vreq["production"]["vreq4_relu_vectors_agree"],
        "vreq_combined_20": vreq["combined"]["coverage"] == "20/20",
        "classifier_all_passed": classifier["all_passed"],
        "independent_run_complete": independent["images"] == 35 and independent["annotations"] == 147,
        "independent_manifest_verified": independent_verify["passed"],
        "three_real_examples": [item["case"] for item in examples] == ["car_valid_box", "dark_no_box", "ordinary_image"]
                                and examples[0]["road_status"] == "car"
                                and examples[1]["road_status"] == "not_located"
                                and "road" not in examples[2],
    }
    result = {"all_passed": all(checks.values()), "checks": checks, "road_result_counts": counts,
              "independent_sequences_confirmed": load(DAY / "day12_independent_sequences/final_summary.json")["confirmed_new_independent_capture_sequences"]}
    output = HERE / "experiment_verification.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
