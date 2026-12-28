#!/usr/bin/env python3
"""Write per-track identities from the verified road and NAT target tables."""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    groups = defaultdict(list)
    for row in read_csv(HERE / "road_recomputed/per_target_unique.csv"):
        key = ("road", row["combo"], row["source"], row["official_sequence_id"],
               row["annotation_id"], row["evaluation_class"])
        groups[key].append((row["image_id"], int(row["unique_selected"]), int(row["unique_and_correct"])))
    for row in read_csv(HERE / "nat_host/per_target.csv"):
        key = ("nat", row["config"], "NAT2021", row["official_sequence_id"],
               row["annotation_id"], row["evaluation_class"])
        groups[key].append((row["image_id"], int(row["selected"]), int(row["selected_and_correct"])))
    rows = []
    for key, values in sorted(groups.items()):
        dataset, config, source, sequence, annotation, evaluation_class = key
        rows.append({"dataset": dataset, "config": config, "source": source,
                     "official_sequence_id": sequence, "annotation_id": annotation,
                     "evaluation_class": evaluation_class, "frames": len(values),
                     "selected_frames": sum(value[1] for value in values),
                     "correct_frames": sum(value[2] for value in values),
                     "selected_any": int(any(value[1] for value in values)),
                     "correct_any": int(any(value[2] for value in values))})
    write_csv(HERE / "track_results.csv", rows)
    summary = defaultdict(lambda: {"tracks": 0, "selected_tracks": 0, "correct_tracks": 0,
                                   "car_tracks": 0, "car_correct_tracks": 0,
                                   "truck_tracks": 0, "truck_correct_tracks": 0})
    for row in rows:
        item = summary[(row["dataset"], row["config"], row["source"])]
        item["tracks"] += 1
        item["selected_tracks"] += row["selected_any"]
        item["correct_tracks"] += row["correct_any"]
        if row["evaluation_class"] in ("car", "truck"):
            label = row["evaluation_class"]
            item[f"{label}_tracks"] += 1
            item[f"{label}_correct_tracks"] += row["correct_any"]
    result = {"all_passed": bool(rows), "tracks": len(rows),
              "groups": [{"dataset": key[0], "config": key[1], "source": key[2], **value}
                         for key, value in sorted(summary.items())]}
    (HERE / "track_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
