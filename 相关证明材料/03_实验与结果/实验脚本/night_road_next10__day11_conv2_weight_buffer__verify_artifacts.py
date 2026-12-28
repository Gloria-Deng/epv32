#!/usr/bin/env python3
"""Verify the archived weight-buffer A/B and write a compact check report."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SECOND = ROOT.parent / "03_开发复现/第二层权重缓冲原型_20261207"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    comparison = json.loads((HERE / "sim/comparison.json").read_text(encoding="utf-8"))
    before, after = comparison["baseline"], comparison["candidate"]
    events = list(csv.DictReader((HERE / "weight_event_comparison.csv").open(encoding="utf-8")))
    scores = list(csv.DictReader((HERE / "scores.csv").open(encoding="utf-8")))
    checks = {
        "same_input": before["input_sha256"] == after["input_sha256"],
        "same_firmware": before["firmware_sha256"] == after["firmware_sha256"],
        "firmware_hash": before["firmware_sha256"] == "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b",
        "baseline_cycles_match_old_control": before["results"]["conv2_cycles"] == 19123 and before["results"]["whole_image_cycles"] == 36504,
        "candidate_cycles": after["results"]["conv2_cycles"] == 17395 and after["results"]["whole_image_cycles"] == 34776,
        "all_profile_checks": all(before["checks"].values()) and all(after["checks"].values()),
        "layer_outputs_equal": all(item["equal"] and item["mismatches"] == 0 for item in comparison["layer_comparison"].values()),
        "ten_scores_equal": comparison["final_ten_scores_equal"] and len(scores) == 10 and all(row["delta"] == "0" for row in scores),
        "first_pass_and_mirror_equal": comparison["first_pass_and_mirror_equal"],
        "event_rows": len(events) == 576,
        "hit_count": sum(row["candidate_hit"] == "1" for row in events) == 432,
        "miss_count": sum(row["candidate_hit"] == "0" for row in events) == 144,
        "saved_cycles": sum(int(row["saved_cycles"]) for row in events) == 1728,
        "four_groups": len({row["group"] for row in events}) == 4,
        "indices_0_to_35": {int(row["group_index"]) for row in events} == set(range(36)),
        "hit_timing": all(row["candidate_cycles"] == "2" and row["candidate_stalls"] == "1" for row in events if row["candidate_hit"] == "1"),
        "miss_timing": all(row["candidate_cycles"] == "6" and row["candidate_stalls"] == "5" for row in events if row["candidate_hit"] == "0"),
        "core_copy_identical": sha(HERE / "research_rtl/epv32_core.v") == sha(ROOT / "01_设计源码/rtl/epv32_core.v"),
        "defs_copy_identical": sha(HERE / "research_rtl/epv32_defs.vh") == sha(ROOT / "01_设计源码/rtl/epv32_defs.vh"),
        "codegen_copy_identical": sha(HERE / "research_source/tools/autotile/codegen.py") == sha(ROOT / "02_验证与工具/tools/autotile/codegen.py"),
        "codegen_diff_empty": (HERE / "codegen.diff").stat().st_size == 0,
        "directed_test_pass": "WBUF36_EPV_TEST PASS" in (HERE / "logs_wbuf36_epv_test.txt").read_text(encoding="utf-8", errors="replace"),
        "autotile_40_pass": "40 passed" in (HERE / "logs_autotile_tests.txt").read_text(encoding="utf-8", errors="replace"),
    }
    vivado_path = HERE / "vivado/summary.json"
    if vivado_path.exists():
        vivado = json.loads(vivado_path.read_text(encoding="utf-8"))
        checks["vivado_same_clock"] = vivado["baseline"]["clock_mhz"] == vivado["candidate"]["clock_mhz"] == 30.303
        checks["vivado_no_setup_violation"] = vivado["baseline"]["wns_ns"] >= 0 and vivado["candidate"]["wns_ns"] >= 0
        checks["vivado_no_hold_violation"] = vivado["baseline"]["whs_ns"] >= 0 and vivado["candidate"]["whs_ns"] >= 0
    report = {"all_passed": all(checks.values()), "checks": checks,
              "formal_files_read_only_by_task": ["rtl", "tools", "sw", "firmware"],
              "firmware_sha256": before["firmware_sha256"], "input_sha256": before["input_sha256"]}
    (HERE / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SECOND.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "verification.json", SECOND / "verification.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        raise RuntimeError("artifact verification failed")


if __name__ == "__main__":
    main()
