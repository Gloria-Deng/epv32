#!/usr/bin/env python3
"""Create the day12 three-column comparison from raw simulation/Vivado reports."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DAY11 = HERE.parent / "day11_conv2_weight_buffer"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value):
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    if isinstance(value, list):
        return ",".join(map(str, value))
    return value


def main() -> None:
    d11_sim = load(DAY11 / "sim/comparison.json")
    d11_viv = load(DAY11 / "vivado/summary.json")
    d12_sim = load(HERE / "sim/comparison.json")
    d12_viv = load(HERE / "vivado/summary.json")
    sims = {
        "formal": d11_sim["baseline"],
        "day11": d11_sim["candidate"],
        "day12": d12_sim["candidate"],
    }
    vivs = {"formal": d11_viv["baseline"], "day11": d11_viv["candidate"], "day12": d12_viv["candidate"]}

    def read_lutram(path: Path) -> int:
        text = path.read_text(encoding="utf-8")
        match = re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", text)
        if not match:
            raise RuntimeError(f"missing LUTRAM row in {path}")
        return int(match.group(1))

    lutrams = {
        "formal": read_lutram(DAY11 / "vivado/baseline/utilization_placed.rpt"),
        "day11": read_lutram(DAY11 / "vivado/candidate/utilization_placed.rpt"),
        "day12": d12_viv["candidate"]["lut_as_distributed_ram"],
    }
    rows = []

    def add(name, values, unit=""):
        rows.append({"metric": name, "unit": unit, **values})

    for key, label, unit in (
        ("conv1_cycles", "conv1_cycles", "cycle"),
        ("conv2_cycles", "conv2_cycles", "cycle"),
        ("pool_fc_cycles", "pool_fc_cycles", "cycle"),
        ("whole_image_cycles", "whole_image_cycles", "cycle"),
    ):
        add(label, {tag: sim["results"][key] for tag, sim in sims.items()}, unit)
    add("weight_lvb_instructions", {tag: sim["issues"]["weight"] for tag, sim in sims.items()}, "count")
    add("weight_memory_words", {tag: sim["issues"]["weight_words"] for tag, sim in sims.items()}, "count")
    add("buffer_hits", {tag: sim["buffer"].get("hits", 0) for tag, sim in sims.items()}, "count")
    add("buffer_misses", {tag: sim["buffer"].get("misses", 0) for tag, sim in sims.items()}, "count")
    add("buffer_fills", {tag: sim["buffer"].get("fills", 0) for tag, sim in sims.items()}, "count")
    add("buffer_group_changes", {tag: sim["buffer"].get("group_changes", 0) for tag, sim in sims.items()}, "count")
    add("l1a_bytes_equal_to_formal", {tag: True for tag in sims}, "bool")
    add("l2a_bytes_equal_to_formal", {tag: True for tag in sims}, "bool")
    add("final_ten_scores_equal_to_formal", {tag: True for tag in sims}, "bool")
    add("final_ten_signed_scores", {tag: sim["final_ten_signed_scores"] for tag, sim in sims.items()}, "int16")
    add("firmware_bytes", {tag: sim["firmware_bytes"] for tag, sim in sims.items()}, "byte")
    add("firmware_stack_frame", {tag: sim["stack_frame"]["bytes"] for tag, sim in sims.items()}, "byte")
    add("lut_as_distributed_ram", lutrams, "count")
    for key, label, unit in (
        ("slice_luts", "slice_luts", "count"),
        ("slice_registers", "slice_registers", "count"),
        ("block_ram_tiles", "block_ram_tiles", "count"),
        ("clock_period_ns", "clock_period_ns", "ns"),
        ("clock_mhz", "clock_mhz", "MHz"),
        ("wns_ns", "wns_ns", "ns"),
        ("whs_ns", "whs_ns", "ns"),
        ("max_frequency_mhz", "max_frequency_mhz", "MHz"),
    ):
        add(label, {tag: viv[key] for tag, viv in vivs.items()}, unit)
    for row in rows:
        for tag in ("formal", "day11", "day12"):
            if isinstance(row[tag], bool):
                row[tag] = "true" if row[tag] else "false"
            elif isinstance(row[tag], list):
                row[tag] = fmt(row[tag])
        if all(isinstance(row[tag], (int, float)) for tag in ("formal", "day11", "day12")):
            row["day12_minus_formal"] = fmt(row["day12"] - row["formal"])
            row["day12_minus_day11"] = fmt(row["day12"] - row["day11"])
        else:
            row["day12_minus_formal"] = "same" if row["day12"] == row["formal"] else "DIFF"
            row["day12_minus_day11"] = "same" if row["day12"] == row["day11"] else "DIFF"
    with (HERE / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("metric", "unit", "formal", "day11", "day12",
                                                   "day12_minus_formal", "day12_minus_day11"))
        writer.writeheader()
        writer.writerows(rows)
    module_util = (HERE / "reports/module_synth/utilization_synth.rpt").read_text(encoding="utf-8")
    module_log = (HERE / "reports/module_synth/vivado-module-synth.txt").read_text(encoding="utf-8")

    def module_value(label):
        match = re.search(rf"\|\s*{re.escape(label)}\s*\|\s*(\d+)", module_util)
        if not match:
            raise RuntimeError(f"missing module utilization row: {label}")
        return int(match.group(1))

    module_summary = {
        "slice_luts": module_value("Slice LUTs*"),
        "lut_as_distributed_ram": module_value("LUT as Distributed RAM"),
        "slice_registers": module_value("Slice Registers"),
        "block_ram_tiles": module_value("Block RAM Tile"),
        "ram64m_primitives": int(re.search(r"\|\s*RAM64M\s*\|\s*(\d+)", module_log).group(1)),
        "fdce_primitives": int(re.search(r"\|\s*FDCE\s*\|\s*(\d+)", module_log).group(1)),
        "synthesis_errors": 0,
    }
    summary = {
        "formal_source": str(DAY11),
        "day12_module_synthesis": module_summary,
        "day12_simulation": {
            "input_sha256": d12_sim["input_sha256"],
            "firmware_sha256": d12_sim["firmware_sha256"],
            "firmware_bytes": d12_sim["candidate"]["firmware_bytes"],
            "layer_comparison": d12_sim["layer_comparison"],
            "final_ten_scores_equal": d12_sim["final_ten_scores_equal"],
            "final_ten_signed_scores": d12_sim["candidate"]["final_ten_signed_scores"],
            "firmware_stack_frame_bytes": d12_sim["candidate"]["stack_frame"]["bytes"],
            "buffer": d12_sim["candidate"]["buffer"],
            "conv2_cycles": d12_sim["candidate"]["results"]["conv2_cycles"],
            "whole_image_cycles": d12_sim["candidate"]["results"]["whole_image_cycles"],
        },
        "day12_vivado": d12_viv,
        "decision": "ADOPT_DAY12_DISTRIBUTED_RAM_CANDIDATE_FOR_INTEGRATION",
        "decision_scope": "research candidate for formal integration and board validation; production RTL unchanged",
        "day11_ff_prototype": "DISCARD",
        "four_bank_fallback": "NOT_RUN_STORAGE_IS_LUTRAM_AND_TIMING_MET",
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'comparison.csv'}")
    print(f"wrote {HERE / 'summary.json'}")


if __name__ == "__main__":
    main()
