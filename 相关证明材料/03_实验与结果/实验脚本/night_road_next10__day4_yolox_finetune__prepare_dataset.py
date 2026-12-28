#!/usr/bin/env python3
"""Build full-image YOLOX training data from the verified day-1 annotations."""
from __future__ import annotations

import csv
import json
import shutil
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
OUT = Path("E:/codexproject/epv32_yolox_night_20261207")
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coco_class(source, source_class):
    if source == "mio":
        return {
            "car": 0,
            "bus": 5,
            "articulated_truck": 7,
            "single_unit_truck": 7,
            "pickup_truck": 7,
            "work_van": 7,
            "motorized_vehicle": 7,
        }.get(source_class)
    return {
        "Car": 0,
        "Buses": 5,
        "Trucks": 7,
        "Tractor": 7,
        "Semi-Trailers": 7,
        "Empty Semi-Trailers": 7,
    }.get(source_class)


def main():
    frames = read_csv(DAY1 / "frames.csv")
    grouped = defaultdict(list)
    for row in read_csv(DAY1 / "annotations.csv"):
        grouped[row["frame_id"]].append(row)
    excluded = {row["frame_id"] for row in read_csv(DAY1 / "duplicate_exclusions.csv")}
    selected = []
    for frame in frames:
        if frame["source"] == "mio":
            if frame["original_split"] not in {"train", "dev"} or frame["frame_id"] in excluded:
                continue
            split = frame["original_split"]
        else:
            if frame["original_split"] == "dev":
                split = "dev"
            elif frame["original_split"] in {"train", "unassigned"}:
                split = "train"
            else:
                continue
        selected.append((split, frame))

    for split in ("train", "dev"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = []
    class_counts = Counter()
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for split, frame in selected:
            source = frame["source"]
            photo = frame["photo"]
            if source == "mio":
                payload = tar.extractfile(members[photo]).read()
            else:
                payload = Path(frame["image_path"]).read_bytes()
            image_name = f"{source}_{Path(photo).stem}.jpg"
            image_path = OUT / "images" / split / image_name
            label_path = OUT / "labels" / split / f"{Path(image_name).stem}.txt"
            image_path.write_bytes(payload)
            width, height = int(frame["image_width"]), int(frame["image_height"])
            objects = []
            skipped = Counter()
            for annotation in grouped[frame["frame_id"]]:
                class_id = coco_class(source, annotation["source_class"])
                if class_id is None:
                    skipped["unmapped_class"] += 1
                    continue
                left = max(0., float(annotation["left"]))
                top = max(0., float(annotation["top"]))
                right = min(float(width), float(annotation["left"]) + float(annotation["width"]))
                bottom = min(float(height), float(annotation["top"]) + float(annotation["height"]))
                box_width, box_height = right - left, bottom - top
                if box_width < 2 or box_height < 2:
                    skipped["small_or_outside"] += 1
                    continue
                objects.append((class_id, left, top, box_width, box_height))
                class_counts[(split, class_id)] += 1
            with label_path.open("w", encoding="utf-8") as stream:
                for class_id, left, top, box_width, box_height in objects:
                    cx = (left + box_width / 2) / width
                    cy = (top + box_height / 2) / height
                    stream.write(f"{class_id} {cx:.10f} {cy:.10f} {box_width / width:.10f} {box_height / height:.10f}\n")
            manifest.append(dict(
                split=split, source=source, source_frame_id=frame["frame_id"], original_split=frame["original_split"],
                date=frame["date"], photo=photo, image_path=str(image_path), label_path=str(label_path),
                image_width=width, image_height=height, objects=len(objects),
                car=sum(item[0] == 0 for item in objects), bus=sum(item[0] == 5 for item in objects),
                truck=sum(item[0] == 7 for item in objects), skipped_unmapped=skipped["unmapped_class"],
                skipped_small_or_outside=skipped["small_or_outside"]))
    manifest.sort(key=lambda row: (row["split"], row["source"], row["photo"]))
    write_csv(OUT / "manifest.csv", manifest)
    class_rows = [dict(split=split, class_id=class_id, count=count)
                  for (split, class_id), count in sorted(class_counts.items())]
    write_csv(OUT / "class_counts.csv", class_rows)
    summary = dict(
        root=str(OUT), train_images=sum(row["split"] == "train" for row in manifest),
        dev_images=sum(row["split"] == "dev" for row in manifest),
        train_objects=sum(row["objects"] for row in manifest if row["split"] == "train"),
        dev_objects=sum(row["objects"] for row in manifest if row["split"] == "dev"),
        excluded_mio_duplicate_images=len(excluded),
        no_vehicle_images=0,
        class_counts={f"{split}_{class_id}": count for (split, class_id), count in sorted(class_counts.items())},
        notes=[
            "TrafficNight train uses 2023-10-26 and 2023-10-29, including the one additional 2023-10-29 photo.",
            "TrafficNight dev uses 2023-10-27 and 2023-11-01. The three holdout dates are not used.",
            "MIO train excludes 13 content-duplicate images; MIO dev and holdout remain unchanged.",
            "Boxes are axis-aligned JSON or official MIO boxes, clipped to image bounds.",
            "No image is confirmed vehicle-free; missing annotations are not negatives."])
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
