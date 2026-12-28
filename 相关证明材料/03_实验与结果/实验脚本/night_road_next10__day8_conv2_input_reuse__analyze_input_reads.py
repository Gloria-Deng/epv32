#!/usr/bin/env python3
"""Quantify repeated conv2 input reads and the 8x4 spill-within-20-VRF upper bound."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "profile_baseline"


def main():
    events = list(csv.DictReader((PROFILE / "input_l1a_read_events.csv").open(encoding="utf-8")))
    counts = Counter(int(row["address"], 16) for row in events)
    stalls = Counter()
    for row in events:
        stalls[int(row["address"], 16)] += int(row["stall_cycles"])
    duplicate_reads = len(events) - len(counts)
    duplicate_stalls = sum(stalls[address] * (count - 1) / count for address, count in counts.items())
    candidate_input_reads = 2 * 4 * 4 * (10 * 6)  # two y tiles, four oc groups, four q, 10x6 words
    candidate_weight_lvb = 2 * 4 * 4 * 9       # two y tiles, four oc groups, four q, nine taps
    input_saving = len(events) - candidate_input_reads
    weight_saving = 576 - candidate_weight_lvb
    result = dict(
        current=dict(input_reads=len(events), unique_input_words=len(counts), duplicate_reads=duplicate_reads,
                     input_stalls=sum(stalls.values()), duplicate_read_stalls_upper_bound=duplicate_stalls,
                     frequency_histogram=dict(Counter(counts.values()))),
        candidate_8x4_spill20=dict(
            input_reads=candidate_input_reads, input_reads_saved=input_saving,
            weight_lvb=candidate_weight_lvb, weight_lvb_saved=weight_saving,
            theoretical_cycle_upper_bound=input_saving * 2 + weight_saving * 6,
            note="Upper bound before accumulator spill/reload, extra address calculation, and loop overhead. Physical VRF remains 20; 32 accumulators are allocated with spills."),
        interpretation=[
            "The same 400 input words are read 2,304 times; frequencies are 4, 8, or 16.",
            "An 8x4 output tile covers the 8x8 output with two y tiles instead of four 4x4 tiles.",
            "Each 8x4 tile needs a 10x6 input window, so input reads fall from 2,304 to 1,920 and weight LVB events from 576 to 288.",
            "The candidate only makes sense if the allocator's spill cost stays below the 2,496-cycle upper bound."])
    (HERE / "input_read_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
