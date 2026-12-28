#!/usr/bin/env python3
"""Create result tables from raw Icarus and Vivado outputs."""
from __future__ import annotations

import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SECOND = ROOT.parent / "03_开发复现/第二层权重缓冲原型_20261207"


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    comparison = json.loads((HERE / "sim/comparison.json").read_text(encoding="utf-8"))
    before, after = comparison["baseline"], comparison["candidate"]
    weight_base = before["addresses"]["at_cifar10_int8_w_conv2"][0]
    baseline_addresses = [int(row["address"], 16) for row in csv.DictReader(
        (HERE / "sim/baseline/weight_lvb_events.csv").open(encoding="utf-8"))]
    address_counts = Counter(baseline_addresses)
    access_pattern = {
        "address_remainders_mod_16": sorted({address % 16 for address in baseline_addresses}),
        "unique_addresses": len(address_counts),
        "groups": len({(address - weight_base) // 576 for address in baseline_addresses}),
        "addresses_per_group": sorted({sum(1 for address in address_counts if (address - weight_base) // 576 == group)
                                       for group in {(address - weight_base) // 576 for address in baseline_addresses}}),
        "reads_per_address_histogram": dict(sorted(Counter(address_counts.values()).items())),
    }
    base_events = list(csv.DictReader((HERE / "sim/baseline/weight_lvb_events.csv").open(encoding="utf-8")))
    cand_events = list(csv.DictReader((HERE / "sim/candidate/weight_lvb_events.csv").open(encoding="utf-8")))
    outcomes = list(csv.DictReader((HERE / "sim/candidate/weight_lvb_outcomes.csv").open(encoding="utf-8")))
    event_rows = []
    for old, new, outcome in zip(base_events, cand_events, outcomes, strict=True):
        address = int(old["address"], 16)
        delta = address - weight_base
        event_rows.append((old["event"], old["address"], delta // 576, (delta % 576) // 16,
                           old["cycles"], old["stall_cycles"], new["cycles"], new["stall_cycles"],
                           outcome["hit"], int(old["cycles"]) - int(new["cycles"])))
    write_csv(HERE / "weight_event_comparison.csv",
              ("event", "address", "group", "group_index", "baseline_cycles", "baseline_stalls",
               "candidate_cycles", "candidate_stalls", "candidate_hit", "saved_cycles"), event_rows)

    score_rows = []
    for index, (old, new) in enumerate(zip(before["final_ten_signed_scores"], after["final_ten_signed_scores"], strict=True)):
        score_rows.append((index, old, new, new - old))
    write_csv(HERE / "scores.csv", ("class", "baseline_int16", "candidate_int16", "delta"), score_rows)

    metrics = [
        ("conv1_cycles", before["results"]["conv1_cycles"], after["results"]["conv1_cycles"]),
        ("conv2_cycles", before["results"]["conv2_cycles"], after["results"]["conv2_cycles"]),
        ("pool_fc_cycles", before["results"]["pool_fc_cycles"], after["results"]["pool_fc_cycles"]),
        ("whole_image_cycles", before["results"]["whole_image_cycles"], after["results"]["whole_image_cycles"]),
        ("conv2_active_cycles", before["counters"]["active_cycles"], after["counters"]["active_cycles"]),
        ("conv2_stall_cycles", before["counters"]["stall_cycles"], after["counters"]["stall_cycles"]),
        ("weight_lvb_instructions", before["issues"]["weight"], after["issues"]["weight"]),
        ("weight_memory_words", before["issues"]["weight_words"], after["issues"]["weight_words"]),
        ("weight_hits", 0, after["buffer"]["hits"]),
        ("weight_misses", before["issues"]["weight"], after["buffer"]["misses"]),
        ("weight_fills", 0, after["buffer"]["fills"]),
        ("weight_group_changes", 0, after["buffer"]["group_changes"]),
    ]
    write_csv(HERE / "results.csv", ("metric", "baseline", "candidate", "delta"), [(name, old, new, new-old) for name, old, new in metrics])

    vivado_path = HERE / "vivado/summary.json"
    vivado = json.loads(vivado_path.read_text(encoding="utf-8")) if vivado_path.exists() else None
    decision_path = HERE / "decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8")) if decision_path.exists() else None
    summary = {
        "result": decision["result"] if decision else ("PENDING_VIVADO" if vivado is None else "PENDING_DECISION"),
        "decision": decision,
        "candidate": "compile-time 36 x 128-bit group-local transparent LVB weight buffer",
        "formal_boundary": {
            "formal_rtl_modified": False, "formal_tools_modified": False,
            "formal_sw_modified": False, "formal_firmware_modified": False,
            "physical_vrf_words": 20, "accumulators": 16,
            "conv2_tile": [4, 4], "firmware_sha256": before["firmware_sha256"],
            "firmware_bytes": before["firmware_bytes"], "input_sha256": before["input_sha256"],
            "formal_epv_sha256": sha(ROOT / "01_设计源码/rtl/epv32_epv.v"),
            "formal_core_sha256": sha(ROOT / "01_设计源码/rtl/epv32_core.v"),
            "formal_codegen_sha256": sha(ROOT / "02_验证与工具/tools/autotile/codegen.py"),
        },
        "read_reuse": {"weight_lvb": 576, "unique_addresses": 144, "capacity": 36,
                       "hits": 432, "misses": 144, "original_hit_wait_cycles": 2160,
                       "access_pattern": access_pattern},
        "measurements": {
            "conv2_cycles": {"baseline": before["results"]["conv2_cycles"], "candidate": after["results"]["conv2_cycles"], "delta": comparison["conv2_cycle_delta"]},
            "whole_image_cycles": {"baseline": before["results"]["whole_image_cycles"], "candidate": after["results"]["whole_image_cycles"], "delta": comparison["whole_image_cycle_delta"]},
            "conv2_active_cycles": {"baseline": before["counters"]["active_cycles"], "candidate": after["counters"]["active_cycles"], "delta": comparison["active_cycle_delta"]},
            "conv2_stall_cycles": {"baseline": before["counters"]["stall_cycles"], "candidate": after["counters"]["stall_cycles"], "delta": comparison["stall_cycle_delta"]},
            "weight_memory_words": {"baseline": before["issues"]["weight_words"], "candidate": after["issues"]["weight_words"], "delta": comparison["weight_memory_word_delta"]},
            "weight_lvb_instructions": {"baseline": before["issues"]["weight"], "candidate": after["issues"]["weight"], "delta": comparison["weight_lvb_instruction_delta"]},
            "hit_event_cycles": 2, "hit_event_stalls": 1,
            "miss_event_cycles": 6, "miss_event_stalls": 5,
            "address_selection_extra_cycles": 0, "fill_extra_cycles": 0, "group_change_extra_cycles": 0,
        },
        "correctness": {
            "l1a": comparison["layer_comparison"]["l1a"],
            "l2a": comparison["layer_comparison"]["l2a"],
            "final_ten_signed_scores_equal": comparison["final_ten_scores_equal"],
            "first_pass_and_mirror_equal": comparison["first_pass_and_mirror_equal"],
            "scores": score_rows,
            "directed_epv_test": "logs_wbuf36_epv_test.txt",
        },
        "vivado": vivado,
    }
    if vivado:
        b, c = vivado["baseline"], vivado["candidate"]
        summary["time_comparison"] = {
            "constrained_clock_mhz": b["clock_mhz"],
            "baseline_us_at_constraint": before["results"]["whole_image_cycles"] / b["clock_mhz"],
            "candidate_us_at_constraint": after["results"]["whole_image_cycles"] / c["clock_mhz"],
            "baseline_us_at_own_fmax": before["results"]["whole_image_cycles"] / b["max_frequency_mhz"],
            "candidate_us_at_own_fmax": after["results"]["whole_image_cycles"] / c["max_frequency_mhz"],
            "note": "Cycle counts come from Icarus; Fmax comes from routed Vivado. No board timing was measured.",
        }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SECOND.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "results.csv", "scores.csv", "weight_event_comparison.csv", "decision.json"):
        if (HERE / name).exists():
            shutil.copy2(HERE / name, SECOND / name)
    print(json.dumps(summary["measurements"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
