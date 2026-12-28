#!/usr/bin/env python3
"""Verify the delivered day-11 decision numbers against saved combination outputs."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ENTRY = HERE.parent / "day11_road_entry"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    dev = load(ENTRY / "combinations_road_head/dev/summary.json")
    bdd = load(ENTRY / "combinations_road_head/bdd_final15/summary.json")
    drone = load(ENTRY / "combinations_road_head/dronevehicle/summary.json")
    uavdt = load(ENTRY / "combinations_road_head/uavdt/summary.json")
    checks = {
        "dev_182_targets": dev["targets"] == 182,
        "formal_56_37_10": dev["combos"]["oldloc_oldcls"]["target_metrics"]["with_suitable_candidate"] == 56
                           and dev["combos"]["oldloc_oldcls"]["target_metrics"]["selected"] == 37
                           and dev["combos"]["oldloc_oldcls"]["target_metrics"]["selected_and_correct"] == 10,
        "formal_night_9_5_0": dev["combos"]["oldloc_oldcls"]["by_group"]["source"]["traffic"] == {
            "targets": 74, "with_suitable_candidate": 9, "selected": 5, "selected_and_correct": 0,
            "selected_another": 16, "returned_full_image": 44},
        "corrected_128_78_14": dev["combos"]["newloc_oldcls"]["target_metrics"]["with_suitable_candidate"] == 128
                               and dev["combos"]["newloc_oldcls"]["target_metrics"]["selected"] == 78
                               and dev["combos"]["newloc_oldcls"]["target_metrics"]["selected_and_correct"] == 14,
        "dev_archive_scores_152": dev["combos"]["oldloc_oldcls"]["archive_score_matches"] == 152
                                  and dev["combos"]["newloc_oldcls"]["archive_score_matches"] == 152,
        "dev_archive_boxes_152": dev["combos"]["oldloc_oldcls"]["archive_box_matches"] == 152
                                 and dev["combos"]["newloc_oldcls"]["archive_box_matches"] == 152,
        "road_small_night_2_mio_34": dev["combos"]["newloc_newcls"]["by_group"]["source"]["traffic"]["selected_and_correct"] == 2
                                     and dev["combos"]["newloc_newcls"]["by_group"]["source"]["mio"]["selected_and_correct"] == 34,
        "bdd_final_15": bdd["frames"] == 15,
        "bdd_formal_3_1": bdd["combos"]["oldloc_oldcls"]["frame_metrics"]["locator_found"] == 3
                          and bdd["combos"]["oldloc_oldcls"]["frame_metrics"]["reported_vehicle"] == 1,
        "bdd_both_4_13": bdd["combos"]["newloc_newcls"]["frame_metrics"]["locator_found"] == 4
                         and bdd["combos"]["newloc_newcls"]["frame_metrics"]["reported_vehicle"] == 13,
        "dronevehicle_18": drone["frames"] == 18,
        "dronevehicle_formal_0_15": drone["combos"]["oldloc_oldcls"]["frame_metrics"]["locator_found"] == 0
                                    and drone["combos"]["oldloc_oldcls"]["frame_metrics"]["reported_vehicle"] == 15,
        "dronevehicle_both_0_10": drone["combos"]["newloc_newcls"]["frame_metrics"]["locator_found"] == 0
                                  and drone["combos"]["newloc_newcls"]["frame_metrics"]["reported_vehicle"] == 10,
        "uavdt_50": uavdt["targets"] == 50,
        "uavdt_formal_1": uavdt["combos"]["oldloc_oldcls"]["target_metrics"]["selected_and_correct"] == 1,
        "uavdt_both_2": uavdt["combos"]["newloc_newcls"]["target_metrics"]["selected_and_correct"] == 2,
    }
    baseline_p95 = dev["combos"]["oldloc_oldcls"]["timing_ms"]["first/all"]["local_total_ms"]["p95"]
    checks["dev_p95_within_1p25"] = all(
        item["timing_ms"]["first/all"]["local_total_ms"]["p95"] <= baseline_p95 * 1.25
        for item in dev["combos"].values())
    formal_no_vehicle_reports = (bdd["combos"]["oldloc_oldcls"]["frame_metrics"]["reported_vehicle"]
                                 + drone["combos"]["oldloc_oldcls"]["frame_metrics"]["reported_vehicle"])
    candidate_no_vehicle_reports = (bdd["combos"]["newloc_newcls"]["frame_metrics"]["reported_vehicle"]
                                    + drone["combos"]["newloc_newcls"]["frame_metrics"]["reported_vehicle"])
    checks["combined_no_vehicle_formal_16"] = formal_no_vehicle_reports == 16
    checks["combined_no_vehicle_candidate_23"] = candidate_no_vehicle_reports == 23
    checks["candidate_rejected_on_no_vehicle_false_trigger"] = candidate_no_vehicle_reports > formal_no_vehicle_reports
    result = {"checks": checks, "all_passed": all(checks.values()),
              "decision": "不采用 road_small 道路组合，正式配置不变"}
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
