#!/usr/bin/env python3
"""Verify image bytes, labels, sequence isolation and non-overlap for new night groups."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY1 = ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    bdd = read_csv(HERE / "images.csv")
    uavdt = read_csv(HERE / "uavdt_images.csv")
    drone = read_csv(HERE / "dronevehicle_images.csv")
    bdd_boxes = read_csv(HERE / "annotations.csv")
    uavdt_boxes = read_csv(HERE / "uavdt_annotations.csv")
    checks = {}
    for name, rows in (("bdd", bdd), ("uavdt", uavdt), ("dronevehicle", drone)):
        checks[f"{name}_images_exist"] = all(Path(row["image_path"]).is_file() for row in rows)
        checks[f"{name}_sha256_match"] = all(hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest()
                                             == row["sha256"] for row in rows)
        checks[f"{name}_dimensions_match"] = all(
            (int(row["width"]), int(row["height"])) == Image.open(row["image_path"]).size for row in rows)
    checks["bdd_58_candidates"] = len(bdd) == 58
    checks["bdd_49_confirmed_no_vehicle"] = sum(row["review_status"] == "confirmed_no_vehicle" for row in bdd) == 49
    checks["bdd_5_pending"] = sum(row["review_status"] == "pending" for row in bdd) == 5
    checks["bdd_3_has_vehicle"] = sum(row["review_status"] == "has_vehicle" for row in bdd) == 3
    checks["bdd_1_excluded_not_night"] = sum(row["review_status"] == "excluded_not_night" for row in bdd) == 1
    checks["bdd_19_enhanced_confirmations"] = sum(
        row["review_status"] == "confirmed_no_vehicle" and "enhanced" in row["label_source"] for row in bdd) == 19
    checks["bdd_confirmed_labels_zero"] = all(int(row["vehicle_count"] or 0) == 0 for row in bdd
                                               if row["review_status"] == "confirmed_no_vehicle")
    checks["bdd_has_vehicle_boxes"] = all(int(row["vehicle_count"] or 0) > 0 for row in bdd
                                          if row["review_status"] == "has_vehicle")
    checks["bdd_pending_excluded"] = all(row["split_use"] == "excluded_pending" for row in bdd
                                         if row["review_status"] == "pending")
    checks["bdd_not_night_excluded"] = all(row["split_use"] == "excluded_not_night" for row in bdd
                                           if row["review_status"] == "excluded_not_night")
    checks["bdd_has_vehicle_excluded"] = all(row["split_use"] == "excluded_has_vehicle" for row in bdd
                                             if row["review_status"] == "has_vehicle")
    checks["uavdt_5_images"] = len(uavdt) == 5
    checks["uavdt_4_sequences"] = len({row["sequence"] for row in uavdt}) == 4
    checks["uavdt_50_boxes"] = len(uavdt_boxes) == 50
    counts = defaultdict(int)
    for row in uavdt_boxes:
        counts[row["category"]] += 1
    checks["uavdt_46_car_1_truck_3_bus"] = (counts["car"], counts["truck"], counts["bus"]) == (46, 1, 3)
    checks["uavdt_all_final_eval"] = all(row["split_use"] == "final_eval" for row in uavdt)
    checks["uavdt_all_night"] = all(row["timeofday"] == "night" for row in uavdt)
    checks["dronevehicle_25_candidates"] = len(drone) == 25
    checks["dronevehicle_18_final_no_vehicle"] = sum(row["split_use"] == "final_eval" for row in drone) == 18
    checks["dronevehicle_5_has_vehicle"] = sum(row["split_use"] == "excluded_has_vehicle" for row in drone) == 5
    checks["dronevehicle_2_pending"] = sum(row["split_use"] == "excluded_pending" for row in drone) == 2
    checks["dronevehicle_final_labels_no_vehicle"] = all(
        row["review_status"] == "confirmed_no_vehicle" and int(row["vehicle_count"] or 0) == 0
        for row in drone if row["split_use"] == "final_eval")
    checks["bdd_sequence_not_split"] = all(len({row["split_use"] for row in bdd if row["sequence"] == sequence}) == 1
                                           for sequence in {row["sequence"] for row in bdd})
    checks["uavdt_sequence_not_split"] = all(len({row["split_use"] for row in uavdt if row["sequence"] == sequence}) == 1
                                             for sequence in {row["sequence"] for row in uavdt})
    checks["dronevehicle_sequence_not_split"] = all(len({row["split_use"] for row in drone if row["sequence"] == sequence}) == 1
                                                   for sequence in {row["sequence"] for row in drone})
    old_photos = {row["photo"] for row in read_csv(DAY1 / "frames.csv")}
    checks["no_day1_photo_overlap"] = not ({row["photo"] for row in bdd + uavdt + drone} & old_photos)
    checks["combined_annotations_53"] = len(bdd_boxes) == 53 and {(row["photo"], row["annotation_id"], row["category"]) for row in bdd_boxes if row["source"] == "UAVDT GT whole"} == {(row["photo"], row["annotation_id"], row["category"]) for row in uavdt_boxes}
    checks["bdd_confirmed_split_into_train_dev_final"] = {row["split_use"] for row in bdd if row["review_status"] == "confirmed_no_vehicle"} == {"train", "dev", "final_eval"}
    checks["bdd_all_reviewed"] = all(row["review_status"] in {"confirmed_no_vehicle", "pending", "excluded_not_night", "has_vehicle"} for row in bdd)
    final_labels = read_csv(HERE / "final_labels.csv")
    checks["final_labels_cover_final_images"] = {row["photo"] for row in final_labels} == {row["photo"] for row in bdd + uavdt + drone if row["split_use"] == "final_eval"}
    checks["final_labels_38"] = len(final_labels) == 38
    checks["final_labels_only_confirmed"] = all(row["review_status"] in {"confirmed_no_vehicle", "official_annotations"} for row in final_labels)
    result = {"checks": checks, "all_passed": all(checks.values()),
              "remaining_gap": "The exact 58 Detection 2020 candidates and 18 aerial no-vehicle images are available. Five BDD and two DroneVehicle images remain pending and are excluded; dates and official DroneVehicle sequence names remain unknown."}
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
