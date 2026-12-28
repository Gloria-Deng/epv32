#!/usr/bin/env python3
"""Evaluate the frozen day-12 candidate images with the existing road entry.

The command verifies the manifest by default. Add --run only after the road
parameters are frozen. It never trains or updates model files.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from prepare_independent import RemoteZip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
OLD_LOCATOR = BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx"
CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def iou(box, annotation) -> float:
    left, top, width, height = box
    other_left, other_top = float(annotation["left"]), float(annotation["top"])
    other_width, other_height = float(annotation["width"]), float(annotation["height"])
    intersection_width = max(0.0, min(left + width, other_left + other_width) - max(left, other_left))
    intersection_height = max(0.0, min(top + height, other_top + other_height) - max(top, other_top))
    intersection = intersection_width * intersection_height
    union = width * height + other_width * other_height - intersection
    return intersection / union if union > 0 else 0.0


def remote_archive(rows: list[dict]) -> RemoteZip | None:
    remote_rows = [row for row in rows if row.get("remote_image_url") and row.get("remote_image_member")]
    if not remote_rows:
        return None
    fields = ("zip_offset", "zip_packed_size", "zip_method", "zip_crc32")
    if not all(all(row.get(field) for field in fields) for row in remote_rows):
        return RemoteZip(remote_rows[0]["remote_image_url"])
    archive = RemoteZip.__new__(RemoteZip)
    archive.url = remote_rows[0]["remote_image_url"]
    archive.session = requests.Session()
    archive.members = {}
    for row in remote_rows:
        archive.members[row["remote_image_member"]] = (
            int(row["zip_offset"]), int(row["zip_packed_size"]), int(row["zip_method"]), int(row["zip_crc32"]))
    return archive


def image_bytes(row: dict, archive: RemoteZip | None) -> bytes:
    local = row.get("local_image_path", "")
    if local and Path(local).is_file():
        return Path(local).read_bytes()
    if archive is None or row["remote_image_member"] not in archive.members:
        raise FileNotFoundError(f"No local image or complete remote ZIP metadata for {row['photo']}")
    return archive.read(row["remote_image_member"])


def verify(rows: list[dict], annotations: list[dict]) -> dict:
    photos = [row["photo"] for row in rows]
    checks = {
        "manifest_not_empty": bool(rows),
        "unique_photos": len(photos) == len(set(photos)),
        "only_confirmed_visual_or_official_labels": all(
            row["review_status"] in {"confirmed_no_vehicle", "official_annotations"} for row in rows),
        "no_pending_rows": all(row["review_status"] != "pending" for row in rows),
        "no_vehicle_rows_have_zero_boxes": all(
            row["candidate_kind"] != "no_vehicle_candidate" or row["review_status"] != "confirmed_no_vehicle"
            or not any(item["photo"] == row["photo"] for item in annotations) for row in rows),
        "positive_rows_have_boxes": all(
            row["candidate_kind"] != "vehicle_positive" or any(item["photo"] == row["photo"] for item in annotations)
            for row in rows),
        "fitting_disabled": all(int(row.get("fitting_allowed", "0")) == 0 for row in rows),
        "sequence_independence_not_overclaimed": all(
            row.get("independence_status") != "confirmed_new_capture_sequence" for row in rows),
        "remote_source_complete": all(
            row.get("local_image_path") or (row.get("remote_image_url") and row.get("remote_image_member"))
            for row in rows),
    }
    zip_metadata_complete = all(
        row.get("local_image_path") or all(row.get(field) for field in
                                           ("zip_offset", "zip_packed_size", "zip_method", "zip_crc32"))
        for row in rows)
    return {"checks": checks, "passed": all(checks.values()), "images": len(rows),
            "annotations": len(annotations), "status_counts": dict(Counter(row["review_status"] for row in rows)),
            "zip_metadata_complete": zip_metadata_complete}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "evaluation_manifest.csv")
    parser.add_argument("--annotations", type=Path, default=HERE / "annotations.csv")
    parser.add_argument("--out", type=Path, default=HERE / "evaluation")
    parser.add_argument("--locator", type=Path, default=OLD_LOCATOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--run", action="store_true", help="Run frozen-parameter CPU evaluation; default only verifies")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = read_csv(args.manifest)
    annotations = read_csv(args.annotations)
    if args.limit:
        rows = rows[:args.limit]
    result = verify(rows, annotations)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205")]
    from eval_cifar_flip import image_reference
    from road_decision import decide_road
    from road_preparation import RoadPreparation

    preparation = RoadPreparation("aerial", locator_model=args.locator)
    _, reference = image_reference(args.classifier, True)
    archive = remote_archive(rows)
    with ThreadPoolExecutor(max_workers=8) as workers:
        payloads = list(workers.map(lambda row: image_bytes(row, archive), rows))
    annotations_by_photo = defaultdict(list)
    for item in annotations:
        annotations_by_photo[item["photo"]].append(item)

    output = []
    for index, (row, payload) in enumerate(zip(rows, payloads, strict=True), 1):
        pixels, _ = preparation.prepare(io.BytesIO(payload), 12)
        scores = reference(pixels[None])[0].astype(np.int16)
        prediction = int(scores.argmax())
        selection = preparation.last_selection
        decision = decide_road(selection, prediction)
        chosen = tuple(float(value) for value in selection["chosen_pixels"])
        candidates = [(iou(chosen, item), item) for item in annotations_by_photo[row["photo"]]]
        overlap, owner = max(candidates, key=lambda pair: (pair[0], pair[1]["annotation_id"])) if candidates else (0.0, None)
        selected_owner = owner["annotation_id"] if owner is not None and overlap >= 0.2 else ""
        expected_class = int(owner["final_class_id"]) if selected_owner and owner["final_class_id"] else ""
        item = dict(row)
        item.update({
            "prediction": prediction,
            "predicted_class": CLASSES[prediction],
            "locator_found": int(bool(selection["found"])),
            "legacy_reported_vehicle": int(prediction in {1, 9}),
            "reported_vehicle": int(decision["report_vehicle"]),
            "road_status": decision["status"],
            "road_located": int(decision["located"]),
            "chosen_left": chosen[0], "chosen_top": chosen[1], "chosen_width": chosen[2], "chosen_height": chosen[3],
            "selected_annotation_id": selected_owner,
            "selected_annotation_class": expected_class,
            "selected_and_correct": int(bool(selected_owner) and prediction == expected_class),
            "selected_iou": overlap,
            **{f"score_{name}": int(scores[class_id]) for class_id, name in enumerate(CLASSES)},
            **{f"{name}_ms": value for name, value in preparation.last_timings.items()},
        })
        output.append(item)
        print(f"{index}/{len(rows)} {row['photo']} {CLASSES[prediction]}", flush=True)

    write_csv(args.out / "per_image_results.csv", output)
    groups = defaultdict(list)
    for row in output:
        groups[(row["candidate_kind"], row["scene"])].append(row)
    summary = []
    for (kind, scene), items in sorted(groups.items()):
        summary.append({
            "candidate_kind": kind, "scene": scene, "images": len(items),
            "locator_found": sum(int(row["locator_found"]) for row in items),
            "legacy_reported_vehicle": sum(int(row["legacy_reported_vehicle"]) for row in items),
            "reported_vehicle": sum(int(row["reported_vehicle"]) for row in items),
            "road_not_located": sum(row["road_status"] == "not_located" for row in items),
            "road_vehicle_unconfirmed": sum(row["road_status"] == "vehicle_unconfirmed" for row in items),
            "selected_and_correct": sum(int(row["selected_and_correct"]) for row in items),
            "car_images": sum(int(row["car_count"]) > 0 for row in items),
            "truck_images": sum(int(row["truck_count"]) > 0 for row in items),
        })
    write_csv(args.out / "summary.csv", summary)
    (args.out / "run_complete.json").write_text(json.dumps({
        "images": len(output), "annotations": len(annotations), "parameters_frozen_by_user": True,
        "training_performed": False, "model_files_modified": False,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
