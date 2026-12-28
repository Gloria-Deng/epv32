#!/usr/bin/env python3
"""Verify the delivered DroneVehicle-Night CSVs and local files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir
    checks = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    required = [
        "images.csv", "annotations.csv", "sequence_manifest.csv", "sources.csv",
        "candidate_review.csv", "confirmed_no_vehicle.csv", "summary.json", "README.md",
    ]
    for name in required:
        check(f"exists_{name}", (out / name).is_file())

    images = read_csv(out / "images.csv")
    annotations = read_csv(out / "annotations.csv")
    sequences = read_csv(out / "sequence_manifest.csv")
    candidates = read_csv(out / "candidate_review.csv")
    no_vehicle = read_csv(out / "confirmed_no_vehicle.csv")
    sources = read_csv(out / "sources.csv")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    check("images_51", len(images) == 51, str(len(images)))
    check("candidates_25", len(candidates) == 25, str(len(candidates)))
    check("context_26", sum(row["role"] == "sequence_context" for row in images) == 26)
    counts = Counter(row["visual_review_status"] for row in candidates)
    check("candidate_no_vehicle_18", counts["confirmed_no_vehicle"] == 18, str(dict(counts)))
    check("candidate_vehicle_5", counts["confirmed_vehicle"] == 5)
    check("candidate_pending_2", counts["pending"] == 2)
    check("confirmed_no_vehicle_csv_18", len(no_vehicle) == 18)
    check("all_confirmed_rows", all(row["visual_review_status"] == "confirmed_no_vehicle" for row in no_vehicle))
    check("candidate_labels_all_empty", all(int(row["official_box_count"]) == 0 for row in candidates))
    check("candidate_ir_all_viewed", all(row["paired_ir_viewed"] == "yes" for row in candidates))

    image_ids = {row["image_id"] for row in images}
    check("unique_image_ids", len(image_ids) == len(images))
    check("unique_image_hashes", len({row["image_sha256"] for row in images}) == len(images))
    missing_files = []
    hash_mismatches = []
    byte_mismatches = []
    label_hash_mismatches = []
    ir_missing = []
    for row in images:
        image_path = Path(row["local_image"])
        label_path = Path(row["local_label"])
        if not image_path.is_file() or not label_path.is_file():
            missing_files.append(row["image_id"])
            continue
        image_data = image_path.read_bytes()
        label_data = label_path.read_bytes()
        if hashlib.sha256(image_data).hexdigest() != row["image_sha256"]:
            hash_mismatches.append(row["image_id"])
        if len(image_data) != int(row["image_bytes"]):
            byte_mismatches.append(row["image_id"])
        if hashlib.sha256(label_data).hexdigest() != row["label_sha256"]:
            label_hash_mismatches.append(row["image_id"])
        if row["paired_ir_viewed"] == "yes" and not Path(row["paired_ir_local"]).is_file():
            ir_missing.append(row["image_id"])
    check("all_local_files_exist", not missing_files, ",".join(missing_files))
    check("all_image_hashes_match", not hash_mismatches, ",".join(hash_mismatches))
    check("all_image_bytes_match", not byte_mismatches, ",".join(byte_mismatches))
    check("all_label_hashes_match", not label_hash_mismatches, ",".join(label_hash_mismatches))
    check("all_reviewed_ir_files_exist", not ir_missing, ",".join(ir_missing))
    check("all_dimensions_840x712", all(row["width"] == "840" and row["height"] == "712" for row in images))

    check("annotations_835", len(annotations) == 835, str(len(annotations)))
    check("annotation_image_ids_exist", all(row["image_id"] in image_ids for row in annotations))
    per_image = Counter(row["image_id"] for row in annotations)
    expected_per_image = {row["image_id"]: int(row["official_box_count"]) for row in images}
    check("annotation_counts_match_images", all(per_image[image_id] == count for image_id, count in expected_per_image.items()))
    check("annotation_coordinates_numeric", all(all(float(row[key]) == float(row[key]) for key in ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")) for row in annotations))
    check("annotation_classes_known", all(row["class_raw"] in {"car", "truck", "bus", "van", "feright_car"} for row in annotations))
    check("annotation_final_class_mapping", all(
        row["final_class_id"] == ("1" if row["class_raw"] == "car" else "9" if row["class_raw"] == "truck" else "")
        for row in annotations
    ))

    check("sequences_25", len(sequences) == 25, str(len(sequences)))
    check("sequence_frames_sum_51", sum(int(row["reviewed_frames"]) for row in sequences) == 51)
    check("sequence_boxes_sum_835", sum(int(row["official_boxes"]) for row in sequences) == 835)
    check("no_complete_no_vehicle_sequence", sum(row["complete_no_vehicle_sequence"] == "yes" for row in sequences) == 0)
    check("official_sequence_unknown", all(row["official_sequence_name"] == "unknown" for row in sequences))
    check("capture_date_unknown", all(row["capture_date"] == "unknown" for row in sequences))
    check("camera_model_unknown", all(row["camera_model"] == "unknown" for row in sequences))
    check("summary_matches", summary["candidate_counts"] == {
        "confirmed_no_vehicle": 18, "confirmed_vehicle": 5, "pending": 2, "total": 25,
    })
    source_urls = {row["url"] for row in sources}
    check("official_sources_present", {
        "https://github.com/bsfsf/DroneVehicle-Night",
        "https://doi.org/10.57760/sciencedb.32435",
        "https://www.scidb.cn/detail?dataSetId=19bef4848c2c4a7d8bdb63896670f96c",
    }.issubset(source_urls))

    result = {
        "passed": all(item["passed"] for item in checks),
        "checks_total": len(checks),
        "checks_passed": sum(item["passed"] for item in checks),
        "checks": checks,
    }
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
