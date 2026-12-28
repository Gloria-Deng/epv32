#!/usr/bin/env python3
"""Recount current source-photo geometry from geometry_corrected/targets.csv, or reproduce the historical road333_answers.csv calculation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def recount_geometry(rows):
    table1, table2, table3 = Counter(), Counter(), Counter()
    attribution, reorder_frames = Counter(), set()
    archived_correct = manual_correct = auto_correct = lucky = reorder_targets = 0
    agreement = {(True, True): "both_correct", (True, False): "manual_only",
                 (False, True): "auto_only", (False, False): "both_wrong"}
    for row in rows:
        label = int(row["label"])
        outcomes = {}
        for view in ("archived", "manual", "auto"):
            scores = [int(row[f"{view}_score_{name}"]) for name in CLASSES]
            outcomes[view] = scores.index(max(scores)) == label
        hit = row["selected_owner"] == row["road_target_id"] and int(row["locator_found"]) == 1
        if hit:
            reason = "selected"
        elif float(row["best_candidate_iou"]) < 0.5:
            reason = "no_suitable_candidate"
        elif int(row["locator_found"]):
            reason = "candidate_exists_but_other_box_selected"
        else:
            reason = "candidate_exists_but_full_image"
        attribution[reason] += 1
        manual, auto = outcomes["manual"], outcomes["auto"]
        result = "not_selected"
        if hit:
            result = "selected_auto_correct" if auto else "selected_auto_wrong"
        table1[result] += 1
        table2[("selected_" if hit else "not_selected_") + ("manual_correct" if manual else "manual_wrong")] += 1
        table3[agreement[manual, auto]] += 1
        archived_correct += outcomes["archived"]
        manual_correct += manual
        auto_correct += auto
        lucky += auto and not hit
        if int(row["eligible_reorder_views"]):
            reorder_targets += 1
            reorder_frames.add((row["source"], row["frame"], row["photo"]))
    return dict(rows=len(rows), frames=len({(r["source"], r["frame"], r["photo"]) for r in rows}),
                table1=dict(table1), table2=dict(table2), table3=dict(table3), attribution=dict(attribution),
                reorder_targets=reorder_targets, reorder_frames=len(reorder_frames), archived_correct=archived_correct,
                manual_correct=manual_correct, auto_correct_by_class_name=auto_correct, auto_correct_not_selected=lucky)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, default=Path(__file__).resolve().parent.parent / "road333_attribution/geometry_corrected/targets.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read(args.answers)
    if rows and "selected_owner" in rows[0]:
        report = recount_geometry(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    labels = {row["road_target_id"]: int(row["label"]) for row in rows}
    selected_auto, selected_manual, manual_auto = Counter(), Counter(), Counter()
    attribution, reorder_frames = Counter(), set()
    archived_correct = reorder_targets = selected_count = auto_without_selection = 0
    for row in rows:
        target_id = row["road_target_id"]
        label = labels[target_id]
        correct = {}
        for view in ("archived", "manual", "auto"):
            scores = [int(row[f"{view}_score_{name}"]) for name in CLASSES]
            correct[view] = scores.index(max(scores)) == label
        archived_correct += correct["archived"]
        cropped = bool(int(row["locator_found"]))
        overlaps = cropped and float(row["formal_iou"]) >= 0.5
        old_hit = overlaps and labels.get(row["old_rule_best_target_id"]) == label
        geometric_hit = overlaps and row["geometric_winner_id"] == target_id
        selected_auto[old_hit, correct["auto"]] += 1
        selected_manual[old_hit, correct["manual"]] += 1
        manual_auto[correct["manual"], correct["auto"]] += 1
        selected_count += old_hit
        auto_without_selection += correct["auto"] and not old_hit
        if geometric_hit:
            reason = "selected"
        elif float(row["best_candidate_010_iou"]) < 0.5:
            reason = "no_suitable_candidate"
        elif cropped:
            reason = "candidate_exists_but_other_box_selected"
        else:
            reason = "candidate_exists_but_full_image"
        attribution[reason] += 1
        if not geometric_hit and float(row["best_candidate_020_iou"]) >= 0.5:
            reorder_targets += 1
            reorder_frames.add((row["source"], row["frame"], row["photo"]))
    report = {
        "rows": len(rows),
        "frames": len({(row["source"], row["frame"], row["photo"]) for row in rows}),
        "table1": {"not_selected": len(rows) - selected_count, "selected_auto_wrong": selected_auto[True, False],
                   "selected_auto_correct": selected_auto[True, True]},
        "table2": {"selected_manual_correct": selected_manual[True, True], "selected_manual_wrong": selected_manual[True, False],
                   "not_selected_manual_correct": selected_manual[False, True], "not_selected_manual_wrong": selected_manual[False, False]},
        "table3": {"both_correct": manual_auto[True, True], "manual_only": manual_auto[True, False],
                   "auto_only": manual_auto[False, True], "both_wrong": manual_auto[False, False]},
        "attribution": dict(attribution),
        "reorder_targets": reorder_targets,
        "reorder_frames": len(reorder_frames),
        "archived_correct": archived_correct,
        "manual_correct": manual_auto[True, True] + manual_auto[True, False],
        "auto_correct_by_class_name": manual_auto[True, True] + manual_auto[False, True],
        "auto_correct_not_selected": auto_without_selection,
    }
    expected = (len(labels) == report["rows"] == 333 and report["frames"] == 241 and
                reorder_targets == len(reorder_frames) == 6 and
                attribution == {"selected": 20, "no_suitable_candidate": 290,
                                "candidate_exists_but_full_image": 15, "candidate_exists_but_other_box_selected": 8} and
                report["table1"] == {"not_selected": 313, "selected_auto_wrong": 12, "selected_auto_correct": 8} and
                report["table2"] == {"selected_manual_correct": 5, "selected_manual_wrong": 15,
                                     "not_selected_manual_correct": 23, "not_selected_manual_wrong": 290} and
                report["table3"] == {"both_correct": 8, "manual_only": 20, "auto_only": 7, "both_wrong": 298})
    report["matches_acceptance"] = expected
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(not expected)


if __name__ == "__main__":
    raise SystemExit(main())
