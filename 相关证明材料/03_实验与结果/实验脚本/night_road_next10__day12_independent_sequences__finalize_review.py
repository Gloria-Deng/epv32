#!/usr/bin/env python3
"""Apply per-image visual decisions and build the frozen evaluation manifest."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BDD_LABELS = Path("E:/codexproject/night_independent_20261207/bdd100k_labels.zip")
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or (list(rows[0]) if rows else []))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    candidates = read_csv(HERE / "candidate_manifest.csv")
    decisions = {row["photo"]: row for row in read_csv(HERE / "review_decisions.csv")}
    reviewed = []
    annotations = []
    with ZipFile(BDD_LABELS) as archive:
        for row in candidates:
            item = dict(row)
            if row["candidate_kind"] == "no_vehicle_candidate":
                decision = decisions.get(row["photo"])
                if decision is None:
                    raise ValueError(f"Missing visual decision for {row['photo']}")
                item["review_status"] = decision["review_status"]
                item["review_reason"] = decision["review_reason"]
                item["label_source"] = "BDD100K legacy per-image label plus visual review"
            else:
                item["review_status"] = "official_annotations"
                item["review_reason"] = "Official BDD100K per-image vehicle boxes; no visual no-vehicle claim"
                item["label_source"] = "BDD100K legacy per-image label"
            item["independence_status"] = "image_unreferenced_only"
            item["capture_sequence_status"] = "unverified; UUID prefix is not an official video/drive ID"
            item["recommended_use"] = "candidate_eval_only_after_sequence_verification"
            item["fitting_allowed"] = 0
            reviewed.append(item)
            if row["candidate_kind"] == "vehicle_positive":
                data = json.loads(archive.read(row["label_member"]))
                objects = [obj for frame in data.get("frames", []) for obj in frame.get("objects", [])]
                for index, obj in enumerate((obj for obj in objects if obj.get("category") in VEHICLES), 1):
                    box = obj["box2d"]
                    category = obj["category"]
                    annotations.append({
                        "photo": row["photo"], "annotation_id": f"{Path(row['photo']).stem}_O{index:03d}",
                        "category": category, "final_class_id": 1 if category == "car" else 9 if category == "truck" else "",
                        "left": box["x1"], "top": box["y1"], "width": box["x2"] - box["x1"],
                        "height": box["y2"] - box["y1"], "source": "BDD100K legacy per-image label",
                        "label_member": row["label_member"], "object_id": obj.get("id", ""),
                    })
    write_csv(HERE / "reviewed_images.csv", reviewed)
    write_csv(HERE / "annotations.csv", annotations)
    evaluation = [row for row in reviewed if row["review_status"] in {"confirmed_no_vehicle", "official_annotations"}]
    write_csv(HERE / "evaluation_manifest.csv", evaluation)

    groups = defaultdict(list)
    for row in reviewed:
        groups[(row["candidate_kind"], row["review_status"], row["scene"])].append(row)
    summary_rows = []
    for (kind, status, scene), rows in sorted(groups.items()):
        summary_rows.append({
            "candidate_kind": kind, "review_status": status, "scene": scene, "images": len(rows),
            "has_vehicle_images": sum(int(row["has_vehicle"]) for row in rows),
            "confirmed_no_vehicle_images": sum(row["review_status"] == "confirmed_no_vehicle" for row in rows),
            "pending_images": sum(row["review_status"] == "pending" for row in rows),
            "car_objects": sum(int(row["car_count"] or 0) for row in rows),
            "truck_objects": sum(int(row["truck_count"] or 0) for row in rows),
            "other_vehicle_objects": sum(int(row["other_vehicle_count"] or 0) for row in rows),
            "independence_status": "image_unreferenced_only",
        })
    write_csv(HERE / "group_summary.csv", summary_rows)
    summary = {
        "reviewed_images": len(reviewed),
        "evaluation_manifest_images": len(evaluation),
        "confirmed_no_vehicle_images": sum(row["review_status"] == "confirmed_no_vehicle" for row in reviewed),
        "has_vehicle_images": sum(row["review_status"] == "has_vehicle" for row in reviewed),
        "pending_images": sum(row["review_status"] == "pending" for row in reviewed),
        "official_positive_images": sum(row["review_status"] == "official_annotations" for row in reviewed),
        "official_positive_car_objects": sum(int(row["car_count"] or 0) for row in reviewed if row["candidate_kind"] == "vehicle_positive"),
        "official_positive_truck_objects": sum(int(row["truck_count"] or 0) for row in reviewed if row["candidate_kind"] == "vehicle_positive"),
        "official_positive_other_vehicle_objects": sum(int(row["other_vehicle_count"] or 0) for row in reviewed if row["candidate_kind"] == "vehicle_positive"),
        "annotation_rows": len(annotations),
        "confirmed_new_independent_capture_sequences": 0,
        "confirmed_new_independent_groups": 0,
        "retained_review_group_images": 38,
        "sequence_independence": "Not established. BDD UUID prefixes are filename groups, not verified official video/drive IDs.",
        "fitting_allowed": False,
    }
    (HERE / "final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
