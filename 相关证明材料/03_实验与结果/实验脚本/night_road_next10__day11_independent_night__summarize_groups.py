#!/usr/bin/env python3
"""Write group, sequence, final-image and scoring-annotation manifests."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_group(label, rows, boxes, use):
    selected = [row for row in rows if row["split_use"] == use]
    return {
        "group": label, "source": selected[0]["source"] if selected else "",
        "view": selected[0]["view"] if selected else "",
        "date": ";".join(sorted({row.get("date", "unknown") for row in selected})) or "none",
        "camera": ";".join(sorted({row.get("camera", "unknown") for row in selected})) or "none",
        "sequences": len({row["sequence"] for row in selected}), "photos": len(selected),
        "has_vehicle": sum(int(row["vehicle_count"] or 0) > 0 for row in selected),
        "confirmed_no_vehicle": sum(row["review_status"] == "confirmed_no_vehicle" for row in selected),
        "pending": sum(row["review_status"] == "pending" for row in selected),
        "explicit_car": sum(int(row["explicit_car_count"] or 0) for row in selected),
        "explicit_truck": sum(int(row["explicit_truck_count"] or 0) for row in selected),
        "other_vehicle": sum(int(row.get("other_vehicle_count") or 0) for row in selected),
        "split_use": use,
    }


def main():
    bdd, uavdt, drone = read_csv("images.csv"), read_csv("uavdt_images.csv"), read_csv("dronevehicle_images.csv")
    bdd_boxes, uavdt_boxes = read_csv("bdd_annotations.csv"), read_csv("uavdt_annotations.csv")
    groups = []
    for use in ("train", "dev", "final_eval", "excluded_pending", "excluded_has_vehicle", "excluded_not_night"):
        group = count_group("BDD100K Detection 2020 candidates", bdd, bdd_boxes, use)
        if group["photos"]:
            groups.append(group)
    groups.append(count_group("UAVDT unused local night frames", uavdt, uavdt_boxes, "final_eval"))
    for use in ("final_eval", "excluded_has_vehicle", "excluded_pending"):
        group = count_group("DroneVehicle-Night empty-label candidates", drone, [], use)
        if group["photos"]:
            groups.append(group)
    write_csv(HERE / "night_groups.csv", groups)

    all_boxes = []
    box_fields = ["photo", "sequence", "view", "annotation_id", "category", "final_class_id",
                  "left", "top", "width", "height", "track", "out_of_view", "occlusion", "source", "split_use"]
    for rows, boxes in ((bdd, bdd_boxes), (uavdt, uavdt_boxes), (drone, [])):
        images = {row["photo"]: row for row in rows}
        for box in boxes:
            image = images[box["photo"]]
            all_boxes.append({
                "photo": box["photo"], "sequence": image["sequence"], "view": image["view"],
                "annotation_id": box["annotation_id"], "category": box["category"],
                "final_class_id": {"car": 1, "truck": 9}.get(box["category"], ""),
                "left": box["left"], "top": box["top"], "width": box["width"], "height": box["height"],
                "track": box.get("track", ""), "out_of_view": box.get("out_of_view", ""),
                "occlusion": box.get("occlusion", ""), "source": box["source"],
                "split_use": image["split_use"],
            })
    write_csv(HERE / "annotations.csv", all_boxes, box_fields)

    final_rows = []
    for row in bdd + uavdt + drone:
        if row["split_use"] != "final_eval":
            continue
        final_rows.append({
            "photo": row["photo"], "sequence": row["sequence"], "source": row["source"],
            "view": row["view"], "date": row.get("date", "unknown"),
            "camera": row.get("camera", "unknown"), "image_path": row["image_path"],
            "review_status": row["review_status"],
            "final_label": "no_vehicle" if row["review_status"] == "confirmed_no_vehicle" else "vehicle",
            "explicit_car_count": int(row["explicit_car_count"] or 0),
            "explicit_truck_count": int(row["explicit_truck_count"] or 0),
            "other_vehicle_count": int(row.get("other_vehicle_count") or 0),
        })
    write_csv(HERE / "final_labels.csv", final_rows)

    sequence_rows = []
    for source, rows in (("BDD100K", bdd), ("UAVDT", uavdt), ("DroneVehicle-Night", drone)):
        by_sequence = defaultdict(list)
        for row in rows:
            by_sequence[row["sequence"]].append(row)
        for sequence, items in sorted(by_sequence.items()):
            uses = {row["split_use"] for row in items}
            sequence_rows.append({
                "source": source, "sequence": sequence,
                "date": ";".join(sorted({row.get("date", "unknown") for row in items})),
                "camera": ";".join(sorted({row.get("camera", "unknown") for row in items})),
                "view": ";".join(sorted({row["view"] for row in items})),
                "images": len(items), "has_vehicle": sum(int(row["vehicle_count"] or 0) > 0 for row in items),
                "confirmed_no_vehicle": sum(row["review_status"] == "confirmed_no_vehicle" for row in items),
                "pending": sum(row["review_status"] == "pending" for row in items),
                "explicit_car": sum(int(row["explicit_car_count"] or 0) for row in items),
                "explicit_truck": sum(int(row["explicit_truck_count"] or 0) for row in items),
                "other_vehicle": sum(int(row.get("other_vehicle_count") or 0) for row in items),
                "split_use": ";".join(sorted(uses)), "photos": ";".join(row["photo"] for row in items),
            })
    write_csv(HERE / "sequence_manifest.csv", sequence_rows)
    print(f"groups={len(groups)} sequences={len(sequence_rows)} boxes={len(all_boxes)} final_images={len(final_rows)}")
    print(Counter(row["split_use"] for row in bdd + uavdt))


if __name__ == "__main__":
    main()
