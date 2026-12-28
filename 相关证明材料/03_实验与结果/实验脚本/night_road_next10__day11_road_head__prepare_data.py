#!/usr/bin/env python3
"""Build road-vehicle, other-vehicle and non-vehicle crop sets for task 6."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY1 = ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split"
DAY5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day5_crop_aspect"
DAY6 = ROOT / "03_实验与结果/results/bench/night_road_next10/day6_int8_candidate"
DEF = ROOT / "03_实验与结果/results/bench/night_road_next10/day11_vehicle_definitions"
WORK = Path("E:/codexproject/day11_road_head")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"),
                str(ROOT / "03_实验与结果/results/bench/road333_tight_crop_20261206")]
from run_tight_crop import direct_training_view


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0., right - left) * max(0., bottom - top)
    return inter / max(1e-9, aw * ah + bw * bh - inter)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    frames = {r["frame_id"]: r for r in read_csv(DAY1 / "frames.csv")}
    annotations = defaultdict(list)
    for row in read_csv(DAY1 / "annotations.csv"):
        annotations[row["frame_id"]].append(row)
    manifest = read_csv("E:/codexproject/epv32_yolox_night_20261207/manifest.csv")
    manifest.extend(dict(source_frame_id=r["frame_id"], source=r["source"], photo=r["photo"], image_path=r["image_path"])
                    for r in frames.values() if r["purpose"] == "historical_reference")
    buffers = {kind: {"images": [], "labels": [], "ids": [], "source_classes": [], "frame_ids": [],
                      "photos": [], "splits": [], "categories": []} for kind in ("train", "dev", "holdout")}
    records = []
    with tarfile.open("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar", "r") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.name.endswith(".jpg") and "/train/" in m.name}
        for number, row in enumerate(manifest, 1):
            frame_id = row["source_frame_id"]
            frame = frames[frame_id]
            if frame["purpose"] == "unused_same_training_date":
                continue
            split = {"training": "train", "development": "dev", "historical_reference": "holdout"}[frame["purpose"]]
            if row["source"] == "mio":
                from io import BytesIO
                with Image.open(BytesIO(tar.extractfile(members[row["photo"]]).read())) as opened:
                    photo = opened.convert("RGB")
            else:
                with Image.open(row["image_path"]) as opened:
                    photo = opened.convert("RGB")
            width, height = photo.size
            vehicle_boxes = []
            for ann in annotations[frame_id]:
                if ann["class_name"] not in {"car", "truck", "other_vehicle"}:
                    continue
                box = tuple(float(ann[k]) for k in ("left", "top", "width", "height"))
                vehicle_boxes.append(box)
                other = ann["class_name"] == "other_vehicle" or ann["source_class"] in {
                    "Tractor", "Semi-Trailers", "Empty Semi-Trailers", "Buses", "bus", "pickup_truck",
                    "work_van", "motorized_vehicle", "non-motorized_vehicle", "motorcycle", "bicycle", "pedestrian"}
                if not other or not int(ann["inside_image"]):
                    continue
                left, top = max(0., box[0]), max(0., box[1])
                right, bottom = min(float(width), box[0] + box[2]), min(float(height), box[1] + box[3])
                bw, bh = right - left, bottom - top
                if min(bw, bh) < 6:
                    continue
                view, _ = direct_training_view(photo, (left, top, bw, bh))
                target = buffers[split]
                target["images"].append(view)
                target["labels"].append(10)
                target["ids"].append(ann["annotation_id"])
                target["source_classes"].append(ann["source_class"])
                target["frame_ids"].append(frame_id)
                target["photos"].append(row["photo"])
                target["splits"].append(split)
                target["categories"].append("other_vehicle" if ann["class_name"] == "other_vehicle" else "nonvehicle_object")
                records.append(dict(id=ann["annotation_id"], split=split, category="other_vehicle" if ann["class_name"] == "other_vehicle" else "nonvehicle_object",
                                    source=row["source"], source_class=ann["source_class"], frame_id=frame_id, photo=row["photo"]))
            # Background patches are non-vehicle crops, not evidence of a no-vehicle photograph.
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(frame_id.encode()).digest()[:8], "little"))
            accepted = 0
            for attempt in range(40):
                if accepted >= 3:
                    break
                side = min(width, height)
                bw = int(rng.integers(max(8, side // 4), max(9, int(side * .65))))
                bh = int(rng.integers(max(8, side // 4), max(9, int(side * .65))))
                left, top = int(rng.integers(0, width - bw + 1)), int(rng.integers(0, height - bh + 1))
                box = (left, top, bw, bh)
                if any(iou(box, vehicle) > .001 for vehicle in vehicle_boxes):
                    continue
                view, _ = direct_training_view(photo, box)
                ident = f"{frame_id}_BG{accepted:02d}"
                target = buffers[split]
                target["images"].append(view)
                target["labels"].append(10)
                target["ids"].append(ident)
                target["source_classes"].append("background_patch")
                target["frame_ids"].append(frame_id)
                target["photos"].append(row["photo"])
                target["splits"].append(split)
                target["categories"].append("nonvehicle_crop")
                records.append(dict(id=ident, split=split, category="nonvehicle_crop", source=row["source"],
                                    source_class="background_patch", frame_id=frame_id, photo=row["photo"]))
                accepted += 1
            if number % 100 == 0 or number == len(manifest):
                print(f"prepared {number}/{len(manifest)} photos", flush=True)
    write_csv(HERE / "other_crop_manifest.csv", records)
    for split, values in buffers.items():
        arrays = {key: np.asarray(value, dtype=np.str_) for key, value in values.items() if key not in {"images", "labels"}}
        arrays["images"] = np.asarray(values["images"], dtype=np.uint8)
        arrays["labels"] = np.asarray(values["labels"], dtype=np.int64)
        np.savez_compressed(WORK / f"other_{split}.npz", **arrays)
        print(split, len(values["labels"]), {c: values["categories"].count(c) for c in sorted(set(values["categories"]))}, flush=True)
    # Reuse task-1's explicit-definition data without modifying it. Broad labels remain available for comparison.
    links = {
        "explicit_mio_train.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/explicit_mio_train.npz"),
        "explicit_traffic_train.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/explicit_traffic_train.npz"),
        "explicit_mio_dev.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/explicit_mio_dev.npz"),
        "explicit_traffic_dev.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/explicit_traffic_dev.npz"),
        "broad_mio_train.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/broad_mio_train.npz"),
        "broad_traffic_train.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/broad_traffic_train.npz"),
        "broad_mio_dev.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/broad_mio_dev.npz"),
        "broad_traffic_dev.npz": Path("E:/codexproject/epv32_day11_vehicle_definitions/broad_traffic_dev.npz"),
    }
    summary = {"other_counts": {split: len(v["labels"]) for split, v in buffers.items()},
               "reused_inputs": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in links.items()},
               "holdout_source": str(DAY5 / "corrected_pixel_training_1p24_views.npz"),
               "no_vehicle_confirmed_available": False}
    (HERE / "data_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
