#!/usr/bin/env python3
"""Verify day-4 image/label splits, counts, bounds, and content disjointness."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path("E:/codexproject/epv32_yolox_night_20261207")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read_csv(DATA / "manifest.csv")
    checks = {}
    checks["train_images_948"] = sum(row["split"] == "train" for row in rows) == 948
    checks["dev_images_152"] = sum(row["split"] == "dev" for row in rows) == 152
    checks["train_objects_4662"] = sum(int(row["objects"]) for row in rows if row["split"] == "train") == 4662
    checks["dev_objects_1324"] = sum(int(row["objects"]) for row in rows if row["split"] == "dev") == 1324
    checks["no_vehicle_images_0"] = all(int(row["objects"]) > 0 for row in rows)
    checks["traffic_dates_isolated"] = not (
        {row["date"] for row in rows if row["split"] == "train" and row["source"] == "traffic"}
        & {row["date"] for row in rows if row["split"] == "dev" and row["source"] == "traffic"})
    checks["mio_photo_ids_disjoint"] = not (
        {row["photo"] for row in rows if row["split"] == "train" and row["source"] == "mio"}
        & {row["photo"] for row in rows if row["split"] == "dev" and row["source"] == "mio"})
    bad_labels = []
    object_counts = Counter()
    hashes = {}
    for row in rows:
        label_path = Path(row["label_path"])
        count = 0
        with label_path.open(encoding="utf-8") as stream:
            for line in stream:
                class_id, cx, cy, width, height = line.split()
                values = [float(cx), float(cy), float(width), float(height)]
                if int(class_id) not in {0, 5, 7} or not all(0 <= value <= 1 for value in values):
                    bad_labels.append((str(label_path), line.strip()))
                if values[0] - values[2] / 2 < -1e-9 or values[1] - values[3] / 2 < -1e-9 or values[0] + values[2] / 2 > 1 + 1e-9 or values[1] + values[3] / 2 > 1 + 1e-9:
                    bad_labels.append((str(label_path), line.strip()))
                object_counts[(row["split"], int(class_id))] += 1
                count += 1
        if count != int(row["objects"]):
            bad_labels.append((str(label_path), f"count {count} versus {row['objects']}"))
        payload = Path(row["image_path"]).read_bytes()
        hashes.setdefault((row["split"], hashlib.sha256(payload).hexdigest()), []).append(row["photo"])
    checks["labels_valid"] = not bad_labels
    train_hashes = {digest for split, digest in hashes if split == "train"}
    dev_hashes = {digest for split, digest in hashes if split == "dev"}
    checks["content_disjoint"] = not (train_hashes & dev_hashes)
    checks["class_counts_match"] = all(
        object_counts[(row["split"], int(row["class_id"]))] == int(row["count"])
        for row in read_csv(DATA / "class_counts.csv"))
    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  bad_labels=bad_labels[:20], cross_split_content_duplicates=len(train_hashes & dev_hashes),
                  object_counts={f"{split}_{class_id}": count for (split, class_id), count in sorted(object_counts.items())})
    (HERE / "dataset_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
