#!/usr/bin/env python3
"""Write compact CSV tables from the measured conv2 profile."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
profile = json.loads((HERE / "profile.json").read_text(encoding="utf-8"))
categories = profile["categories"]
totals = profile["counters"]
labels = {
    "weight_lvb": "权重 LVB",
    "bias_multiplier_lvb": "bias/multiplier LVB",
    "scalar_input_l1a": "输入 l1a 标量读取",
    "vmac4s": "VMAC4S",
    "requant_relu_writeback": "requant/ReLU/写回",
    "other": "其它",
}
with (HERE / "categories.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(("category", "label", "instructions_or_events", "issue_cycles", "stall_cycles", "cycles", "cycle_percent", "stall_percent"))
    for name, row in categories.items():
        writer.writerow((name, labels[name], row["instructions"], row["issue_cycles"], row["stall_cycles"], row["cycles"],
                         f"{row['cycles'] / totals['active_cycles'] * 100:.4f}",
                         f"{row['stall_cycles'] / totals['stall_cycles'] * 100:.4f}"))
    writer.writerow(("total", "合计", totals["commit_cycles"], totals["commit_cycles"], totals["stall_cycles"],
                     totals["active_cycles"], "100.0000", "100.0000"))
with (HERE / "window_bridge.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(("item", "cycles", "status"))
    writer.writerow(("Icarus firmware epv_rd_cycle conv2 window", profile["results"]["conv2_cycles"], "measured in this run"))
    writer.writerow(("Icarus EX-active classified cycles", totals["active_cycles"], "measured in this run"))
    writer.writerow(("firmware window minus EX-active window", profile["results"]["conv2_cycles"] - totals["active_cycles"], "derived; outside idex_valid conv2 range"))
    writer.writerow(("historical PYNQ-Z2 conv2", profile["board_reference"]["conv2_cycles"], "not measured in this run"))
    writer.writerow(("board minus Icarus firmware window", profile["board_reference"]["conv2_cycles"] - profile["results"]["conv2_cycles"], "derived; unresolved counter-window difference"))
    writer.writerow(("board minus EX-active window", profile["board_reference"]["conv2_cycles"] - totals["active_cycles"], "derived; not assigned to any category"))
print("WROTE categories.csv window_bridge.csv")
