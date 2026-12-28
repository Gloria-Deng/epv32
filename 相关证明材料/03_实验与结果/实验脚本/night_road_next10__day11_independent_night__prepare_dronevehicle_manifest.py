#!/usr/bin/env python3
"""Normalize the reviewed DroneVehicle-Night no-vehicle candidates for final evaluation."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dronevehicle_night/images.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = []
    for row in read_csv(SOURCE):
        if row["role"] != "candidate":
            continue
        status = row["visual_review_status"]
        if status == "confirmed_no_vehicle":
            use = "final_eval"
        elif status == "confirmed_vehicle":
            use = "excluded_has_vehicle"
        else:
            use = "excluded_pending"
        output.append({
            "photo": row["image_id"] + ".jpg", "sequence": row["sequence_id"],
            "source": "DroneVehicle-Night V2", "view": "aerial", "date": row["capture_date"],
            "camera": row["camera_model"], "scene": "unknown", "timeofday": "night",
            "width": row["width"], "height": row["height"], "bytes": row["image_bytes"],
            "sha256": row["image_sha256"], "image_path": row["local_image"],
            "official_box_count": row["official_box_count"],
            "explicit_car_count": 0 if status == "confirmed_no_vehicle" else "",
            "explicit_truck_count": 0 if status == "confirmed_no_vehicle" else "",
            "other_vehicle_count": 0 if status == "confirmed_no_vehicle" else "",
            "vehicle_count": 0 if status == "confirmed_no_vehicle" else 1 if status == "confirmed_vehicle" else "",
            "review_status": status, "review_reason": row["review_note"],
            "label_source": "RGB + paired IR per-image visual review 2026-12-07",
            "split_use": use, "confidence": row["confidence"],
            "official_sequence_name": row["official_sequence_name"],
            "paired_ir_local": row["paired_ir_local"], "source_url": row["source_url"],
        })
    write_csv(HERE / "dronevehicle_images.csv", output)
    print(f"images={len(output)} final_no_vehicle={sum(row['split_use']=='final_eval' for row in output)} "
          f"has_vehicle={sum(row['split_use']=='excluded_has_vehicle' for row in output)} "
          f"pending={sum(row['split_use']=='excluded_pending' for row in output)}")


if __name__ == "__main__":
    main()
