#!/usr/bin/env python3
"""Write the resource comparison for the preserved formal and candidate bitstreams."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FORMAL = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz"


def parse(folder: Path) -> dict:
    util = (folder / "utilization_placed.rpt").read_text(encoding="utf-8", errors="replace")
    timing = (folder / "timing_summary_routed.rpt").read_text(encoding="utf-8", errors="replace")
    def one(pattern: str, text: str) -> float:
        match = re.search(pattern, text)
        if not match:
            raise RuntimeError(f"missing {pattern} in {folder}")
        return float(match.group(1))
    summary = timing.split("Design Timing Summary", 1)[1]
    row = re.search(r"\n\s*([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)\s+([-0-9.]+)\s+([-0-9.]+)\s+(\d+)\s+(\d+)", summary)
    if not row:
        raise RuntimeError(f"missing timing row in {folder}")
    lutram = re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", util)
    period = one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+([0-9.]+)\s+([0-9.]+)", timing)
    return {
        "slice_luts": int(one(r"\|\s*Slice LUTs\s*\|\s*(\d+)", util)),
        "slice_registers": int(one(r"\|\s*Slice Registers\s*\|\s*(\d+)", util)),
        "lut_as_distributed_ram": int(lutram.group(1)) if lutram else 0,
        "block_ram_tiles": int(one(r"\|\s*Block RAM Tile\s*\|\s*(\d+)", util)),
        "clock_period_ns": period,
        "clock_mhz": one(r"clk_fpga_0\s+\{[0-9.]+\s+[0-9.]+\}\s+[0-9.]+\s+([0-9.]+)", timing),
        "wns_ns": float(row.group(1)), "whs_ns": float(row.group(5)),
        "max_frequency_mhz": 1000.0 / (period - float(row.group(1))),
    }


def main() -> None:
    formal = parse(FORMAL)
    candidate = parse(HERE / "vivado")
    keys = list(formal)
    rows = [{"metric": key, "formal_archived": formal[key], "candidate_day13": candidate[key],
             "candidate_minus_formal": candidate[key] - formal[key]} for key in keys]
    with (HERE / "resource_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"formal_archived": formal, "candidate_day13": candidate,
              "delta_candidate_minus_formal": {key: candidate[key] - formal[key] for key in keys}}
    (HERE / "resource_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
