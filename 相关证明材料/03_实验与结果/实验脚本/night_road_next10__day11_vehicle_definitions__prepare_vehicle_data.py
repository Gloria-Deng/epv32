#!/usr/bin/env python3
"""Build matched broad-truck and explicit-truck road samples from day-1 annotations."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY1 = ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split"
DAY4 = ROOT / "03_实验与结果/results/bench/night_road_next10/day4_yolox_finetune"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("E:/codexproject/epv32_day11_vehicle_definitions"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if not Path("E:/codexproject/epv32_yolox_night_20261207/manifest.csv").is_file():
        sys.path.insert(0, str(DAY4))
        import prepare_dataset
        prepare_dataset.main()
    frames = {row["frame_id"]: row for row in read_csv(DAY1 / "frames.csv")}
    manifest = read_csv("E:/codexproject/epv32_yolox_night_20261207/manifest.csv")
    excluded = {row["frame_id"] for row in read_csv(DAY1 / "duplicate_exclusions.csv")}
    annotations = read_csv(DAY1 / "annotations.csv")
    grouped = {}
    for row in annotations:
        grouped.setdefault(row["frame_id"], []).append(row)
    old_channels = {"car": 0, "Car": 0, "articulated_truck": 7, "single_unit_truck": 7,
                    "pickup_truck": 7, "work_van": 7, "motorized_vehicle": 7, "Trucks": 7,
                    "Tractor": 7, "Semi-Trailers": 7, "Empty Semi-Trailers": 7}
    explicit = {"car", "Car", "articulated_truck", "single_unit_truck", "Trucks"}
    buffers = {(split, source, arm): {"images": [], "labels": [], "ids": [], "source_classes": [],
                                     "class_names": [], "frame_ids": [], "photos": [], "image_paths": [],
                                     "registered_target_ids": []}
               for split in ("train", "dev") for source in ("mio", "traffic") for arm in ("broad", "explicit")}
    index = []
    crop_counts = Counter()
    for frame_number, row in enumerate(manifest, 1):
        frame = frames[row["source_frame_id"]]
        with Image.open(row["image_path"]) as opened:
            photo = opened.convert("RGB")
        width, height = photo.size
        for annotation in grouped[row["source_frame_id"]]:
            channel = old_channels.get(annotation["source_class"])
            broad = channel in {0, 7}
            clear = annotation["source_class"] in explicit
            record = dict(annotation_id=annotation["annotation_id"], source_frame_id=row["source_frame_id"],
                          source=row["source"], split=row["split"], photo=row["photo"],
                          image_path=row["image_path"], image_sha256=frame["image_sha256"],
                          original_class_name=annotation["class_name"], source_class=annotation["source_class"],
                          yolox_coco_name=annotation["yolox_coco_name"], object_number=annotation["annotation_id"].rsplit("_A", 1)[-1],
                          registered_target_id=annotation["registered_target_id"], inside_image=int(annotation["inside_image"]),
                          old_yolox_channel="" if channel is None else channel,
                          old_truck_label=1 if channel == 0 else 9 if channel == 7 else "",
                          explicit_label=1 if annotation["source_class"] in {"car", "Car"} else 9 if clear else "",
                          broad_eligible=int(broad), explicit_eligible=int(clear),
                          duplicate_excluded=int(row["source_frame_id"] in excluded),
                          left=annotation["left"], top=annotation["top"], width=annotation["width"], height=annotation["height"])
            if not broad:
                record["status"] = "retained_for_localization_not_classification"
                record["reason"] = "not_car_or_old_channel7"
                index.append(record)
                continue
            left = max(0., float(annotation["left"]))
            top = max(0., float(annotation["top"]))
            right = min(float(width), float(annotation["left"]) + float(annotation["width"]))
            bottom = min(float(height), float(annotation["top"]) + float(annotation["height"]))
            box_width, box_height = right - left, bottom - top
            if box_width < 2 or box_height < 2:
                record["status"] = "excluded_small_or_outside"
                record["reason"] = "clipped_box_shorter_than_2px"
                index.append(record)
                continue
            view, geometry = direct_training_view(photo, (left, top, box_width, box_height))
            record.update(status="used", reason="", clipped_left=left, clipped_top=top,
                          clipped_width=box_width, clipped_height=box_height,
                          crop_left=geometry["crop_left"], crop_top=geometry["crop_top"],
                          crop_width=geometry["crop_width"], crop_height=geometry["crop_height"],
                          patch_width=geometry["patch_width"], patch_height=geometry["patch_height"])
            index.append(record)
            crop_counts[(row["source"], row["split"], "broad")] += 1
            for arm in (("broad", "explicit") if clear else ("broad",)):
                target = buffers[(row["split"], row["source"], arm)]
                target["images"].append(view)
                target["labels"].append(1 if channel == 0 else 9)
                target["ids"].append(annotation["annotation_id"])
                target["source_classes"].append(annotation["source_class"])
                target["class_names"].append(annotation["class_name"])
                target["frame_ids"].append(row["source_frame_id"])
                target["photos"].append(row["photo"])
                target["image_paths"].append(row["image_path"])
                target["registered_target_ids"].append(annotation["registered_target_id"])
                crop_counts[(row["source"], row["split"], arm)] += 1
        if frame_number % 100 == 0 or frame_number == len(manifest):
            print(f"prepared {frame_number}/{len(manifest)} photos", flush=True)
    summary = {}
    for (split, source, arm), values in buffers.items():
        path = args.work / f"{arm}_{source}_{split}.npz"
        arrays = {key: np.asarray(value, dtype=np.str_ if key not in {"images", "labels"} else None)
                  for key, value in values.items()}
        arrays["images"] = np.asarray(values["images"], dtype=np.uint8)
        arrays["labels"] = np.asarray(values["labels"], dtype=np.int64)
        np.savez_compressed(path, **arrays)
        counts = Counter(values["labels"])
        raw_counts = Counter(values["source_classes"])
        summary[f"{source}_{split}_{arm}"] = dict(path=str(path), samples=len(values["labels"]), car=counts[1],
                                                 truck=counts[9], raw_classes=dict(sorted(raw_counts.items())))
        print(f"{source}/{split}/{arm}: {len(values['labels'])} car={counts[1]} truck={counts[9]}", flush=True)
    write_csv(HERE / "sample_manifest.csv", index)
    write_csv(HERE / "duplicate_exclusions_applied.csv", read_csv(DAY1 / "duplicate_exclusions.csv"))
    cross = []
    for split in ("train", "dev"):
        for source in ("mio", "traffic"):
            subset = [row for row in index if row["split"] == split and row["source"] == source and row["status"] == "used"]
            for raw_class in sorted({row["source_class"] for row in subset}):
                rows = [row for row in subset if row["source_class"] == raw_class]
                cross.append(dict(split=split, source=source, source_class=raw_class,
                                  original_class_name=rows[0]["original_class_name"],
                                  yolox_channel=rows[0]["old_yolox_channel"],
                                  broad_label=rows[0]["old_truck_label"], explicit_label=rows[0]["explicit_label"],
                                  samples=len(rows), photos=len({row["source_frame_id"] for row in rows})))
    write_csv(HERE / "class_cross_table.csv", cross)
    for split in ("train", "dev"):
        write_csv(HERE / f"{split}_class_cross_table.csv", [row for row in cross if row["split"] == split])
    checks = dict(duplicate_exclusions=len(excluded), duplicate_exclusions_all_excluded_from_new_training=all(
        row["source_frame_id"] not in excluded for row in manifest if row["split"] == "train"),
        broad_train_samples=sum(item["samples"] for key, item in summary.items() if key.endswith("train_broad")),
        broad_dev_samples=sum(item["samples"] for key, item in summary.items() if key.endswith("dev_broad")),
        all_explicit_samples_have_original_metadata=all(len(values["ids"]) == len(values["source_classes"]) == len(values["image_paths"])
                                                        for values in buffers.values()),
        expected_day6_train=4632, expected_day6_dev=1305,
        day6_train_count_reproduced=summary["mio_train_broad"]["samples"] + summary["traffic_train_broad"]["samples"] == 4632,
        day6_dev_count_reproduced=summary["mio_dev_broad"]["samples"] + summary["traffic_dev_broad"]["samples"] == 1305)
    (HERE / "data_summary.json").write_text(json.dumps(dict(datasets=summary, checks=checks), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
