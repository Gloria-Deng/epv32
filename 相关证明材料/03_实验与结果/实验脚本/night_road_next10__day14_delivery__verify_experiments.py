#!/usr/bin/env python3
"""Cross-check the day-14 resident, road, UAV and inherited acceptance results."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY = ROOT / "03_实验与结果/results/bench/night_road_next10"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    resident = load(DAY / "day14_resident_weight_buffer/summary.json")
    road = load(DAY / "day14_road_scoring/summary.json")
    uav = load(DAY / "day14_uav_samples/summary.json")
    inherited = load(DAY / "day12_delivery/experiment_verification.json")
    layout = load(DAY / "day14_resident_weight_buffer/layout_verification.json")
    simulation = load(DAY / "day14_resident_weight_buffer/simulation.json")
    simulation10 = load(DAY / "day14_resident_weight_buffer/simulation_current10.json")
    checks = {
        "inherited_day12_all_passed": inherited.get("all_passed") is True,
        "resident_all_passed": resident.get("all_passed") is True,
        "resident_ready_for_publication": resident.get("status") == "CANDIDATE_READY_FOR_ROOT_PUBLICATION",
        "resident_layout_all_passed": layout.get("all_passed") is True,
        "resident_simulation_all_passed": simulation.get("all_passed") is True,
        "current10_simulation_all_passed": simulation10.get("all_passed") is True,
        "resident_board_no_errors": resident.get("board_runs", 0) > 0 and not resident.get("board_errors"),
        "resident_576_reads_each": resident.get("layout", {}).get("resident_current12_qualifying_reads_each") == 576
                                   and resident.get("layout", {}).get("resident_current10_qualifying_reads_each") == 576,
        "resident_cycle_gain": all(
            resident.get("cycles", {}).get(name, {}).get(f"{key}_formal") is not None
            and resident["cycles"][name][f"{key}_formal"] - resident["cycles"][name][f"{key}_candidate"] == delta
            for name, delta in (("independent_current12", 1728), ("resident_current12", 1728),
                                ("resident_current10", 576)) for key in ("conv2", "whole")),
        "road_all_passed": road.get("all_passed") is True,
        "road_reproduces_day13": road.get("reproduction", {}).get("matches_day13_readme") is True,
        "road_unique_assignment": road.get("unique_assignment", {}).get("legacy_multi_match_outputs") == 0,
        "road_formal_model_retained": road.get("adoption_decision", {}).get("retain_formal_model") is True,
        "road_integer_rule_not_adopted": road.get("adoption_decision", {}).get("adopt_integer_rule") is False,
        "uav_all_passed": uav.get("all_passed") is True,
        "uav_has_positive_and_negative": uav.get("vehicle_image_count", 0) > 0 and uav.get("no_vehicle_image_count", 0) > 0,
        "uav_has_sequence_identity": uav.get("sequence_count", 0) >= 2,
        "uav_has_manual_boxes": uav.get("vehicle_count", 0) > 0,
        "uav_has_road_negatives": uav.get("no_vehicle_false_positives", {}).get("production_night", {}).get("road", {}).get("images", 0) >= 3,
        "uav_same_source": uav.get("source", {}).get("name") == "NAT2021",
    }
    result = {
        "all_passed": all(checks.values()),
        "checks": checks,
        "resident": {
            "status": resident.get("status"), "board_runs": resident.get("board_runs"),
            "cycles": resident.get("cycles"), "vivado": resident.get("vivado"),
        },
        "road": {
            "reproduction": road.get("reproduction", {}).get("actual"),
            "adoption_decision": road.get("adoption_decision"),
        },
        "uav": {
            "source": uav.get("source"), "sequence_count": uav.get("sequence_count"),
            "frame_count": uav.get("frame_count"), "vehicle_count": uav.get("vehicle_count"),
            "evaluation_method": uav.get("evaluation_method"),
            "positive_coverage": uav.get("positive_coverage"),
            "no_vehicle_false_positives": uav.get("no_vehicle_false_positives"),
            "limitations": uav.get("limitations"),
        },
    }
    output = HERE / "integration_verification.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
