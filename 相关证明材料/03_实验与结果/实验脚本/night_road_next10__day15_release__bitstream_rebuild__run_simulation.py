#!/usr/bin/env python3
"""Run day14 functional comparisons against the prepared day15 firmware."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DAY14 = REPO / "03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer"
sys.path.insert(0, str(DAY14))
sys.path.insert(0, str(REPO / "flow"))
import toolchain_env as tc_env
import run_resident_sim as sim
from rebuild_bitstreams import release_created_mapping, short_workspace_drive


def make_cases():
    """Use day14's cases, but UTF-8 permits the Chinese workspace path."""
    original = sim.words_bytes(REPO / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem", 108)
    cases = []

    def add(name, mode, data, adaptive):
        path = sim.WORK / f"{name}.mem"
        padded = data.ljust(512, b"\0")
        path.write_text("".join(f"{int.from_bytes(padded[i:i+4], 'little'):08x}\n"
                                for i in range(0, len(padded), 4)), encoding="ascii")
        cases.append({"name": name, "mode": mode, "adaptive": adaptive, "input": str(path),
                      "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    add("image10_original", 27, original, True)
    add("image10_zero", 27, bytes(300), True)
    add("image10_changed", 27, bytes([17]) * 300, True)
    add("image10_original_again", 27, original, True)
    add("image10_no_mirror", 27, original, False)
    add("image10_balanced", 26, original, True)
    add("image8_fast", 31, original[:192], True)
    add("image8_balanced", 29, original[:192], True)
    add("keyword_zero", 17, bytes(512), False)
    add("keyword_changed", 17, bytes([3]) * 512, False)
    add("keyword_zero_again", 17, bytes(512), False)
    add("image10_after_keyword", 27, original, True)
    for offset in (-12, -6, 6, 12, 24):
        variant = bytes((max(-128, min(127, value - 128 + offset)) & 0xff) for value in original)
        add(f"image10_offset_{offset}", 27, variant, True)
    with (sim.WORK / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("name", "mode", "adaptive", "input", "input_sha256"))
        writer.writeheader()
        writer.writerows(cases)
    (sim.WORK / "cases.txt").write_text("".join(
        f"{case['name']} {case['mode']} {int(case['adaptive'])} {case['input']}\n" for case in cases), encoding="utf-8")
    return cases


def run_tier(tier, verilator, output_root=HERE):
    workspace = short_workspace_drive(output_root)
    try:
        run_tier_impl(tier, verilator, workspace, output_root)
    finally:
        release_created_mapping(output_root)


def run_tier_impl(tier, verilator, workspace, output_root):
    sim.SOURCE = workspace / "prepared/firmware" / tier / "shared"
    sim.WORK = workspace / ("sim_current12" if tier == "current12" else "sim_current10")
    sim.RTL = REPO / "rtl"
    sim.VERILATOR = verilator
    os.environ.update(tc_env.build_subprocess_env(
        {"VERILATOR_ROOT": tc_env.find_verilator_root(verilator) or str(verilator.parent.parent / "share/verilator")},
        include_verilator=True,
    ))
    if sim.WORK.exists():
        shutil.rmtree(sim.WORK)
    sim.WORK.mkdir(parents=True)
    all_cases = make_cases()
    if tier == "current10":
        selected = {"image10_original", "image10_zero", "keyword_zero", "keyword_changed", "image10_after_keyword"}
        cases = [case for case in all_cases if case["name"] in selected]
    else:
        cases = all_cases
    (sim.WORK / "cases.txt").write_text("".join(
        f"{case['name']} {case['mode']} {int(case['adaptive'])} {case['input']}\n" for case in cases), encoding="utf-8")
    formal = sim.run("formal", False, cases)
    candidate = sim.run("candidate", True, cases)
    before = {row["name"]: row for row in formal["rows"]}
    after = {row["name"]: row for row in candidate["rows"]}
    counters = candidate["counters"]
    checks = {
        "all_cases_completed": len(before) == len(after) == len(cases),
        "all_outputs_equal": all(all(before[name][key] == after[name][key] for key in
            ("pool_fc", "counts", *(f"score{i}" for i in range(10)), *(f"final{i}" for i in range(10))))
            for name in before),
        "conv1_unchanged": all(before[name]["l1"] == after[name]["l1"] for name in before),
        "keyword_no_buffer_activity": all(all(value == 0 for value in counters[name].values())
            for name in counters if name.startswith("keyword")),
    }
    if tier == "current12":
        checks.update({
            "writable_image_changes_scores": [before["image10_original"][f"score{i}"] for i in range(10)] != [before["image10_zero"][f"score{i}"] for i in range(10)],
            "writable_keyword_changes_scores": [before["keyword_zero"][f"score{i}"] for i in range(10)] != [before["keyword_changed"][f"score{i}"] for i in range(10)],
            "keyword_reload_same": all(before["keyword_zero"][key] == before["keyword_zero_again"][key] for key in before["keyword_zero"] if key != "name"),
            "image_after_keyword_same": all(before["image10_original"][key] == before["image10_after_keyword"][key] for key in before["image10_original"] if key != "name"),
            "mirror_triggered": any(int(row["counts"]) & 255 == 2 for row in formal["rows"]),
            "mirror_not_triggered": any(int(row["counts"]) & 255 == 1 for row in formal["rows"]),
            "image10_hit_432_miss_144": counters["image10_original"] == {"hits": 432, "misses": 144, "fills": 144, "groups": 4},
            "image10_cycle_gain_1728": int(before["image10_original"]["l2"]) - int(after["image10_original"]["l2"]) == 1728,
            "current12_reference_scores": [before["image10_original"][f"score{i}"] for i in range(10)] == ["23", "53", "-26", "-53", "-52", "-71", "-72", "-56", "33", "37"],
        })
        independent_case = {"name": "independent_image10", "mode": 31, "adaptive": True,
                            "input": str(sim.WORK / "image10_original.mem")}
        independent_firmware = sim.SOURCE.parent / "image10/src/firmware.bin"
        formal_independent = sim.run("formal_independent", False, [independent_case], firmware=independent_firmware)
        independent = sim.run("candidate_independent", True, [independent_case], firmware=independent_firmware,
                              range_mode="independent")
        row = independent["rows"][0]
        checks.update({
            "independent_all_outputs_equal": all(formal_independent["rows"][0][key] == row[key] for key in
                ("pool_fc", "counts", *(f"score{i}" for i in range(10)), *(f"final{i}" for i in range(10)))),
            "independent_hit_432_miss_144": independent["counters"]["independent_image10"] == {"hits": 432, "misses": 144, "fills": 144, "groups": 4},
            "independent_conv2_17395": row["l2"] == "17395",
            "independent_whole_34776": row["image_cycles"] == "34776",
            "independent_cycle_gain_1728": int(formal_independent["rows"][0]["l2"]) - int(row["l2"]) == 1728,
        })
        result = {"formal": formal, "candidate": candidate, "formal_independent": formal_independent,
                  "candidate_independent": independent}
    else:
        checks.update({
            "image10_cycle_gain_576": int(before["image10_original"]["l2"]) - int(after["image10_original"]["l2"]) == 576,
            "image10_hit_144_miss_144": counters["image10_original"] == {"hits": 144, "misses": 144, "fills": 144, "groups": 4},
            "current10_reference_scores": [before["image10_original"][f"score{i}"] for i in range(10)] == ["54", "48", "-33", "-38", "-46", "-57", "-63", "-54", "38", "5"],
        })
        result = {"formal": formal, "candidate": candidate}
    report = {**result, "firmware_source": str(sim.SOURCE), "production_rtl": str(sim.RTL),
              "checks": checks, "all_passed": all(checks.values())}
    output = output_root / f"simulation_{tier}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tier": tier, "checks": checks, "all_passed": report["all_passed"],
                      "report": str(output)}, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("current12", "current10", "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=HERE)
    parser.add_argument("--verilator", type=Path, default=tc_env.find_verilator_bin())
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    tiers = ("current12", "current10") if args.tier == "all" else (args.tier,)
    for tier in tiers:
        run_tier(tier, args.verilator, args.output_root)


if __name__ == "__main__":
    main()
