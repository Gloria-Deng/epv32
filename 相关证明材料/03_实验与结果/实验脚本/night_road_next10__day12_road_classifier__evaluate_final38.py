#!/usr/bin/env python3
"""Evaluate, never fit, the saved rule on the existing 38-image final group."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY = BENCH / "night_road_next10"
ENTRY = DAY / "day11_road_entry/combinations_road_head"
NIGHT = DAY / "day11_independent_night"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def margin(row):
    scores = [int(row[f"score_{name}"]) for name in CLASSES]
    return max(scores[1], scores[9]) - max(scores[i] for i in range(10) if i not in (1, 9))


def main():
    rule = json.loads((HERE / "rule_summary.json").read_text(encoding="utf-8"))["chosen_thresholds"]
    confidence = rule["confidence_threshold"]
    threshold = rule["vehicle_margin_threshold"]
    labels = read_csv(NIGHT / "final_labels.csv")
    expected = {"dashcam": {row["photo"] for row in labels if row["final_label"] == "no_vehicle" and row["view"] == "dashcam"},
                "aerial": {row["photo"] for row in labels if row["final_label"] == "no_vehicle" and row["view"] == "aerial"}}
    rows = []
    for folder, view in (("bdd_final15", "dashcam"), ("dronevehicle", "aerial")):
        frames = [row for row in read_csv(ENTRY / folder / "frames.csv")
                  if row["request_kind"] == "first" and row["combo"] == "newloc_newcls"]
        if {row["photo"] for row in frames} != expected[view]:
            raise ValueError(f"{folder} photo list differs from final_labels.csv")
        for row in frames:
            value = margin(row)
            # newloc_newcls stores road_small prediction separately; formal ten is argmax of the base scores.
            scores = [int(row[f"score_{name}"]) for name in CLASSES]
            formal = int(max(range(10), key=lambda i: scores[i]) in (1, 9))
            road_small = int(int(row["prediction"]) in (1, 9))
            gated = int(float(row["chosen_confidence"]) >= confidence and value >= threshold and road_small)
            rows.append(dict(dataset=folder, frame_id=row["frame_id"], photo=row["photo"], final_label="no_vehicle",
                locator_found=int(row["locator_found"]), chosen_confidence=float(row["chosen_confidence"]),
                vehicle_margin=value, formal_reported_vehicle=formal, road_small_reported_vehicle=road_small,
                gated_road_small_reported_vehicle=gated))
    targets = [row for row in read_csv(ENTRY / "uavdt/targets.csv") if row["combo"] == "newloc_newcls"]
    frames = {row["frame_id"]: row for row in read_csv(ENTRY / "uavdt/frames.csv")
              if row["request_kind"] == "first" and row["combo"] == "newloc_newcls"}
    for row in targets:
        frame = frames[row["frame_id"]]
        value = margin(frame)
        scores = [int(frame[f"score_{name}"]) for name in CLASSES]
        formal_prediction = max(range(10), key=lambda i: scores[i])
        road_prediction = int(frame["prediction"])
        gate = float(frame["chosen_confidence"]) >= confidence and value >= threshold
        rows.append(dict(dataset="uavdt", frame_id=row["frame_id"], photo=row["photo"], final_label=int(row["label"]),
            locator_found=int(frame["locator_found"]), chosen_confidence=float(frame["chosen_confidence"]),
            vehicle_margin=value, formal_reported_vehicle=int(formal_prediction in (1, 9)),
            road_small_reported_vehicle=int(road_prediction in (1, 9)),
            gated_road_small_reported_vehicle=int(gate and road_prediction in (1, 9)),
            selected=int(row["selected"]), formal_selected_and_correct=int(int(row["selected"]) and formal_prediction == int(row["label"])),
            road_small_selected_and_correct=int(int(row["selected"]) and road_prediction == int(row["label"])),
            gated_selected_and_correct=int(int(row["selected"]) and gate and road_prediction == int(row["label"]))))
    write_csv(HERE / "final38_evaluation.csv", rows)

    summary = dict(group="existing day11 final 38; not a new day12 sequence", fitting_used=False,
        confidence_threshold=confidence, vehicle_margin_threshold=threshold, datasets={})
    for dataset in ("bdd_final15", "dronevehicle", "uavdt"):
        items = [row for row in rows if row["dataset"] == dataset]
        if dataset == "uavdt":
            summary["datasets"][dataset] = dict(images=len({row["frame_id"] for row in items}), targets=len(items),
                formal_selected_and_correct=sum(row["formal_selected_and_correct"] for row in items),
                road_small_selected_and_correct=sum(row["road_small_selected_and_correct"] for row in items),
                gated_selected_and_correct=sum(row["gated_selected_and_correct"] for row in items))
        else:
            summary["datasets"][dataset] = dict(images=len(items),
                valid_box_images=sum(row["locator_found"] for row in items),
                formal_reported_vehicle=sum(row["formal_reported_vehicle"] for row in items),
                road_small_reported_vehicle=sum(row["road_small_reported_vehicle"] for row in items),
                gated_reported_vehicle=sum(row["gated_road_small_reported_vehicle"] for row in items),
                formal_valid_box_false_reports=sum(row["locator_found"] and row["formal_reported_vehicle"] for row in items),
                road_small_valid_box_false_reports=sum(row["locator_found"] and row["road_small_reported_vehicle"] for row in items),
                gated_valid_box_false_reports=sum(row["locator_found"] and row["gated_road_small_reported_vehicle"] for row in items))
    no_vehicle = [row for row in rows if row["final_label"] == "no_vehicle"]
    summary["no_vehicle_total"] = dict(images=len(no_vehicle),
        formal_reported_vehicle=sum(row["formal_reported_vehicle"] for row in no_vehicle),
        road_small_reported_vehicle=sum(row["road_small_reported_vehicle"] for row in no_vehicle),
        gated_reported_vehicle=sum(row["gated_road_small_reported_vehicle"] for row in no_vehicle))
    official = {}
    for folder in ("bdd_final15", "dronevehicle"):
        frames = read_csv(ENTRY / folder / "frames.csv")
        for combo in ("oldloc_oldcls", "newloc_newcls"):
            items = [row for row in frames if row["request_kind"] == "first" and row["combo"] == combo]
            official[f"{folder}/{combo}"] = dict(images=len(items),
                valid_box_images=sum(int(row["locator_found"]) for row in items),
                valid_box_reported_vehicle=sum(int(row["locator_found"]) and int(row["reported_vehicle"]) for row in items))
    summary["official_legacy_vs_candidate_valid_box"] = official
    summary["official_legacy_vs_candidate_valid_box"]["total"] = {
        "oldloc_oldcls": sum(item["valid_box_reported_vehicle"] for key, item in official.items() if key.endswith("oldloc_oldcls")),
        "newloc_newcls": sum(item["valid_box_reported_vehicle"] for key, item in official.items() if key.endswith("newloc_newcls"))}
    (HERE / "final38_evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
