#!/usr/bin/env python3
"""Compare the formal 4x4 profile with the failed 8x4 spill candidate."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    baseline = json.loads((HERE / "profile_baseline/profile.json").read_text(encoding="utf-8"))
    candidate = json.loads((HERE / "profile_candidate/profile.json").read_text(encoding="utf-8"))
    build = json.loads((HERE / "candidate.json").read_text(encoding="utf-8"))
    analysis = json.loads((HERE / "input_read_analysis.json").read_text(encoding="utf-8"))
    score_keys = [key for key in baseline["results"] if "score" in key or key == "mirror_decision"]
    score_differences = {key: dict(baseline=baseline["results"][key], candidate=candidate["results"][key],
                                   equal=baseline["results"][key] == candidate["results"][key])
                         for key in score_keys}
    category_rows = []
    for name in baseline["categories"]:
        old, new = baseline["categories"][name], candidate["categories"][name]
        category_rows.append(dict(category=name, baseline_cycles=old["cycles"], candidate_cycles=new["cycles"],
                                  delta=new["cycles"] - old["cycles"], baseline_stalls=old["stall_cycles"],
                                  candidate_stalls=new["stall_cycles"], delta_stalls=new["stall_cycles"] - old["stall_cycles"]))
    result = dict(
        baseline=dict(firmware_cycles=baseline["results"]["conv2_cycles"], active_cycles=baseline["counters"]["active_cycles"],
                      whole_image_cycles=baseline["results"]["whole_image_cycles"], firmware_bytes=baseline["firmware_bytes"],
                      stack_frame_bytes=baseline["stack_frame"]["bytes"]),
        candidate=dict(firmware_cycles=candidate["results"]["conv2_cycles"], active_cycles=candidate["counters"]["active_cycles"],
                       whole_image_cycles=candidate["results"]["whole_image_cycles"], firmware_bytes=candidate["firmware_bytes"],
                       stack_frame_bytes=candidate["stack_frame"]["bytes"]),
        delta=dict(firmware_cycles=candidate["results"]["conv2_cycles"] - baseline["results"]["conv2_cycles"],
                   active_cycles=candidate["counters"]["active_cycles"] - baseline["counters"]["active_cycles"],
                   whole_image_cycles=candidate["results"]["whole_image_cycles"] - baseline["results"]["whole_image_cycles"],
                   firmware_bytes=candidate["firmware_bytes"] - baseline["firmware_bytes"],
                   stack_frame_bytes=candidate["stack_frame"]["bytes"] - baseline["stack_frame"]["bytes"]),
        predicted=analysis["candidate_8x4_spill20"], allocation=build["allocation"],
        categories=category_rows,
        issues=dict(baseline=baseline["issues"], candidate=candidate["issues"]),
        score_differences=score_differences,
        checks=dict(
            baseline_hash_matches_formal=baseline["firmware_sha256"] == "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b",
            only_conv2_changed=build["only_conv2_changed"],
            input_reads_as_predicted=candidate["issues"]["input_lw"] == 1920,
            weight_lvb_as_predicted=candidate["issues"]["weight"] == 288,
            vmac_count_unchanged=candidate["issues"]["vmac4s"] == baseline["issues"]["vmac4s"] == 9216,
            physical_vrf_not_expanded=build["physical_vrf_words"] == 20 and build["configured_vrf_words"] == 19,
            scores_differ=not all(item["equal"] for item in score_differences.values()),
            cycles_regress=candidate["results"]["conv2_cycles"] > baseline["results"]["conv2_cycles"],
            no_board_run=True),
        decision="Reject. The 8x4 tile reduces input and weight reads but spill/reload cost and changed scores eliminate any benefit. Do not run on PYNQ.")
    (HERE / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
