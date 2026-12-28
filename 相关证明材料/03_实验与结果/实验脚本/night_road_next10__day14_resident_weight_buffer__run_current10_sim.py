#!/usr/bin/env python3
"""Compare formal and resident-buffer RTL on the current10 resident firmware."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import run_resident_sim as sim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "flow"))
import toolchain_env as tc_env
SOURCE = tc_env.default_work_dir("day14_current10/shared")
WORK = tc_env.default_work_dir("day14_resident_weight_buffer/sim_current10")


def main():
    global WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--verilator", type=Path, default=tc_env.find_verilator_bin())
    args = parser.parse_args()
    sim.SOURCE, sim.WORK = args.source, args.work_root
    sim.VERILATOR = args.verilator
    WORK = args.work_root
    os.environ.update(tc_env.build_subprocess_env(
        {"VERILATOR_ROOT": tc_env.find_verilator_root(sim.VERILATOR) or str(sim.VERILATOR.parent.parent / "share/verilator")},
        include_verilator=True,
    ))
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    all_cases = sim.make_cases()
    selected = {"image10_original", "image10_zero", "keyword_zero", "keyword_changed", "image10_after_keyword"}
    cases = [case for case in all_cases if case["name"] in selected]
    (WORK / "cases.txt").write_text("".join(
        f"{case['name']} {case['mode']} {int(case['adaptive'])} {case['input']}\n" for case in cases), encoding="ascii")
    formal = sim.run("formal", False, cases)
    candidate = sim.run("resident", True, cases)
    before = {row["name"]: row for row in formal["rows"]}
    after = {row["name"]: row for row in candidate["rows"]}
    checks = {
        "all_outputs_equal": all(all(before[name][key] == after[name][key] for key in
            ("pool_fc", "counts", *(f"score{i}" for i in range(10)), *(f"final{i}" for i in range(10)))) for name in before),
        "conv1_unchanged": all(before[name]["l1"] == after[name]["l1"] for name in before),
        "image10_cycle_gain_576": int(before["image10_original"]["l2"]) - int(after["image10_original"]["l2"]) == 576,
        "image10_hit_144_miss_144": candidate["counters"]["image10_original"] ==
            {"hits": 144, "misses": 144, "fills": 144, "groups": 4},
        "keyword_no_buffer_activity": all(all(value == 0 for value in candidate["counters"][name].values())
            for name in candidate["counters"] if name.startswith("keyword")),
        "keyword_cycles_unchanged": all(before[name]["pool_fc"] == after[name]["pool_fc"]
            for name in before if name.startswith("keyword")),
        "current10_reference_scores": [before["image10_original"][f"score{i}"] for i in range(10)] ==
            ["54", "48", "-33", "-38", "-46", "-57", "-63", "-54", "38", "5"],
    }
    report = {"formal": formal, "candidate": candidate, "checks": checks, "all_passed": all(checks.values())}
    (HERE / "simulation_current10.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
