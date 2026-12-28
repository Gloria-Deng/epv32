#!/usr/bin/env python3
"""Apply original and enhanced per-image visual reviews to the BDD manifest."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PENDING = {
    "b4b99a3e-21dfc344.jpg": "distant red lights remain ambiguous after gamma/autocontrast review; vehicle presence not confirmed",
}
EXCLUDED = {
    "b5a4b486-35c3edb4.jpg": "image is daytime/dusk despite night metadata; excluded from night groups",
}
ENHANCED_CONFIRMED = {
    "b4ef573f-a98f72d3.jpg", "b5d8894a-d99dbb00.jpg", "b6658d33-adfea9cf.jpg",
    "b9fb5382-36e88642.jpg", "bb793416-9423221d.jpg", "bd605431-86ad04a8.jpg",
    "c174b1bd-e90c56a2.jpg", "c1924b4e-09f3abc2.jpg", "c1924b4e-cec324a7.jpg",
    "c2ca6fc5-20262bf2.jpg", "c38bdba6-9a4af57f.jpg", "c8a5ddd2-3dae7adb.jpg",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read_csv(HERE / "bdd_candidates.csv")
    confirmed_sequences = sorted({row["photo"].split("-")[0] for row in rows
                                   if row["photo"] not in PENDING and row["photo"] not in EXCLUDED})
    roles = {sequence: ("train", "dev", "final_eval")[index % 3]
             for index, sequence in enumerate(confirmed_sequences)}
    output = []
    for row in rows:
        photo = row["photo"]
        if photo in PENDING:
            status, reason, source, use = "pending", PENDING[photo], "original + enhanced visual review 2026-12-07", "excluded_pending"
        elif photo in EXCLUDED:
            status, reason, source, use = "excluded_not_night", EXCLUDED[photo], "original visual review 2026-12-07", "excluded_not_night"
        else:
            status, use = "confirmed_no_vehicle", roles[photo.split("-")[0]]
            reason = ("gamma 0.32 + autocontrast review found no car, truck, bus, motor vehicle or bicycle"
                      if photo in ENHANCED_CONFIRMED else "visual review found no car, truck, bus, motor vehicle or bicycle")
            source = ("original + enhanced visual review 2026-12-07"
                      if photo in ENHANCED_CONFIRMED else "per-image visual review 2026-12-07")
        record = {
            "photo": photo, "sequence": photo.split("-")[0], "source": "BDD100K val",
            "view": "dashcam", "date": "unknown", "camera": "front_dashcam_model_unknown",
            "scene": row["scene"], "timeofday": row["timeofday"],
            "width": row["width"], "height": row["height"], "bytes": row.get("bytes", ""),
            "sha256": row.get("sha256", ""), "image_path": row["image_path"],
            "source_object_count": row["source_object_count"], "source_vehicle_count": 0,
            "explicit_car_count": "", "explicit_truck_count": "", "vehicle_count": "",
            "review_status": status, "review_reason": reason, "label_source": source, "split_use": use,
        }
        if status == "confirmed_no_vehicle":
            record["explicit_car_count"] = record["explicit_truck_count"] = record["vehicle_count"] = 0
        output.append(record)
    write_csv(HERE / "images.csv", output)
    write_csv(HERE / "bdd_annotations.csv", [], ["photo", "annotation_id", "category", "left", "top", "width", "height", "source"])
    print(f"images={len(output)} confirmed_no_vehicle={sum(row['review_status'] == 'confirmed_no_vehicle' for row in output)} "
          f"pending={sum(row['review_status'] == 'pending' for row in output)} "
          f"excluded_not_night={sum(row['review_status'] == 'excluded_not_night' for row in output)}")


if __name__ == "__main__":
    main()
