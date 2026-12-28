#!/usr/bin/env python3
"""Export the two per-target localization matching rules from one locator run."""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read_csv(OUT / "day3_targets.csv")
    common = [
        "road_target_id", "npz_index", "npz_id", "source", "frame", "photo",
        "target_number", "label", "class_name", "frame_number", "frame_target_count",
        "forward_calls", "candidate_count", "candidate_count_ge_020",
        "locator_found", "returned_full_image", "chosen_candidate_index",
        "chosen_left_px", "chosen_top_px", "chosen_width_px", "chosen_height_px",
        "chosen_confidence", "formal_iou", "best_candidate_010_id",
        "best_candidate_010_confidence", "best_candidate_010_iou",
        "best_candidate_020_id", "best_candidate_020_confidence", "best_candidate_020_iou",
        "reorder_only_candidate_possible",
    ]
    write_csv(OUT / "day3_old_rule_targets.csv", rows, common + [
        "old_rule_iou", "old_rule_best_iou", "old_rule_best_label",
        "old_rule_best_target_id", "old_rule_state", "old_rule_matched",
    ])
    write_csv(OUT / "day3_geometric_targets.csv", rows, common + [
        "geometric_winner_id", "geometric_matched", "attribution",
    ])
    old = sum(int(row["old_rule_matched"]) for row in rows)
    geometric = sum(int(row["geometric_matched"]) for row in rows)
    print(f"targets={len(rows)} old_rule_selected={old} geometric_selected={geometric}")


if __name__ == "__main__":
    main()
