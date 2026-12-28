#!/usr/bin/env python3
"""Reproduce the audited BDD100K Detection 2020 night-road candidates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}
SCENES = {"city street", "highway", "residential"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames=None):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("E:/codexproject/bdd2020_retry_download/kaggle_candidate/bdd100k_det_20_labels_trainval/bdd100k/labels/det_20/det_val.json"))
    parser.add_argument("--legacy", type=Path, default=PARENT / "bdd_candidates.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()

    raw = args.labels.read_bytes()
    frames = json.loads(raw)
    candidates = []
    night_road = 0
    for frame in frames:
        attributes = frame["attributes"]
        if attributes.get("timeofday") != "night" or attributes.get("scene") not in SCENES:
            continue
        night_road += 1
        labels = frame.get("labels", [])
        vehicles = [item for item in labels if item.get("category") in VEHICLES]
        if vehicles:
            continue
        candidates.append({
            "photo": frame["name"],
            "group": frame["name"].split("-")[0],
            "scene": attributes["scene"],
            "timeofday": attributes["timeofday"],
            "weather": attributes.get("weather", ""),
            "source_object_count": len(labels),
            "source_vehicle_count": 0,
            "label_source": "BDD100K Detection 2020 det_val.json",
        })
    candidates.sort(key=lambda row: row["photo"])
    legacy = read_csv(args.legacy)
    legacy_names = {row["photo"] for row in legacy}
    current_names = {row["photo"] for row in candidates}
    added = sorted(current_names - legacy_names)
    removed = sorted(legacy_names - current_names)

    fields = ["photo", "group", "scene", "timeofday", "weather", "source_object_count", "source_vehicle_count", "label_source"]
    write_csv(args.out / "detection2020_candidates.csv", candidates, fields)
    write_csv(args.out / "difference_added.csv", [row for row in candidates if row["photo"] in added], fields)
    write_csv(args.out / "difference_removed.csv", [row for row in legacy if row["photo"] in removed], list(legacy[0]))
    summary = {
        "label_file": str(args.labels),
        "label_bytes": len(raw),
        "label_sha256": hashlib.sha256(raw).hexdigest(),
        "frame_count": len(frames),
        "night_road_count": night_road,
        "detection2020_candidate_count": len(candidates),
        "legacy_candidate_count": len(legacy),
        "intersection_count": len(current_names & legacy_names),
        "added_count": len(added),
        "removed_count": len(removed),
        "added": added,
        "removed": removed,
        "vehicle_categories": sorted(VEHICLES),
        "scenes": sorted(SCENES),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
