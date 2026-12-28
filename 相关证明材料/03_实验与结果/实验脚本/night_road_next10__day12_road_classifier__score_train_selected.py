#!/usr/bin/env python3
"""Score the existing epoch-2 formal choices on the 948 training photos.

The detector is not run. Only the frozen local INT8 classifier is evaluated on
crops reconstructed from saved candidate geometry and cached original photos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
TASK5 = BENCH / "night_road_next10/day11_detection_crop"
ROAD_HEAD = BENCH / "night_road_next10/day11_road_head"
BASE = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
WORK = Path("E:/codexproject/day12_road_classifier_work")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(TASK5), str(ROAD_HEAD)]
from common import detector_view, grouped, iou_xywh, photo_open, read_csv, tar_members
from train_cifar_multiview import read_bundle


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotation_label(source_class):
    if source_class in {"car", "Car"}:
        return 1
    if source_class in {"articulated_truck", "single_unit_truck", "Trucks", "Tractor", "Semi-Trailers", "Empty Semi-Trailers"}:
        return 9
    return 10


def load_road_module():
    spec = importlib.util.spec_from_file_location("day12_road_head_experiment", ROAD_HEAD / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute even when the temporary score cache exists")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    cache = WORK / "train_selected_scores.npz"
    output = HERE / "train_selected_crops.csv"
    source_files = [TASK5 / "train_detection_frames.csv", TASK5 / "train_detection_candidates.csv",
                    DAY1 / "annotations.csv", ROAD_HEAD / "road_readout.npz", ROAD_HEAD / "bias10.npz",
                    BENCH / "image_truck_diverse_20261205/training_review/vehicle_readout.npz",
                    BASE / "cifar_int8.h"]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in source_files}
    metadata_path = WORK / "train_selected_scores.json"
    if cache.exists() and output.exists() and metadata_path.exists() and not args.force:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("source_sha256") == source_hashes:
            print(f"reuse {cache}")
            return

    frames = read_csv(TASK5 / "train_detection_frames.csv")
    candidates = grouped(read_csv(TASK5 / "train_detection_candidates.csv"), "frame_id")
    annotations = grouped(read_csv(DAY1 / "annotations.csv"), "frame_id")
    manifest = [row for row in read_csv(Path("E:/codexproject/epv32_yolox_night_20261207/manifest.csv"))
                if row["split"] == "train"]
    manifest_by_id = {row["source_frame_id"]: row for row in manifest}
    selected = []
    for frame in frames:
        if int(frame["chosen_index"]) < 0 or float(frame["chosen_confidence"]) < .20:
            continue
        candidate = next(row for row in candidates[frame["frame_id"]]
                         if int(row["candidate_index"]) == int(frame["chosen_index"]))
        selected.append((frame, candidate))
    if len(selected) != 783:
        raise ValueError(f"expected 783 valid formal choices, found {len(selected)}")

    road = load_road_module()
    params, head = read_bundle(BASE)
    with np.load(ROAD_HEAD / "bias10.npz", allow_pickle=False) as data:
        delta = data["delta"].copy()
    with np.load(ROAD_HEAD / "road_readout.npz", allow_pickle=False) as data:
        road_weights, road_bias = data["weights"].copy(), data["bias"].copy()
    with np.load(BENCH / "image_truck_diverse_20261205/training_review/vehicle_readout.npz", allow_pickle=False) as data:
        old_weights, old_bias = data["weight"].copy(), data["bias"].copy()

    images, rows = [], []
    tar_path = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
    with tarfile.open(tar_path, "r:") as tar:
        members = tar_members(tar)
        for number, (frame, candidate) in enumerate(selected, 1):
            source_row = manifest_by_id[frame["frame_id"]]
            photo = photo_open(source_row, members, tar)
            norm = tuple(float(candidate[key]) for key in ("cx", "cy", "w", "h"))
            confidence = float(candidate["confidence"])
            images.append(np.asarray(detector_view(photo, norm, confidence), dtype=np.uint8))
            box = tuple(float(candidate[key]) for key in ("left_px", "top_px", "width_px", "height_px"))
            best_iou, best_label, best_annotation = 0., 10, ""
            for annotation in annotations[frame["frame_id"]]:
                gt = tuple(float(annotation[key]) for key in ("left", "top", "width", "height"))
                value = iou_xywh(box, gt)
                if value > best_iou:
                    best_iou = value
                    best_label = annotation_label(annotation["source_class"])
                    best_annotation = annotation["annotation_id"]
            background = int(best_iou < .50)
            rows.append(dict(frame_id=frame["frame_id"], source=frame["source"], photo=frame["photo"],
                candidate_index=int(candidate["candidate_index"]), confidence=confidence,
                priority=float(candidate["priority"]), left_px=box[0], top_px=box[1], width_px=box[2], height_px=box[3],
                best_annotation_id=best_annotation, best_annotation_label=best_label, best_annotation_iou=best_iou,
                background=background, foreground_car_truck=int(not background and best_label in (1, 9)),
                foreground_other=int(not background and best_label == 10)))
            if number % 100 == 0 or number == 1:
                print(f"cropped {number}/{len(selected)}", flush=True)

    images = np.asarray(images, dtype=np.uint8)
    features, scores = road.features(images, params, head)
    predictions, votes = road.predict_variants(scores, features, delta, road_weights, road_bias, old_weights, old_bias)
    methods = ("formal_ten", "road_small", "old_vehicle_head", "always_car")
    for index, row in enumerate(rows):
        row["vehicle_margin"] = int(max(scores[index, 1], scores[index, 9]) - max(
            [scores[index, class_id] for class_id in range(10) if class_id not in (1, 9)]))
        row["car_minus_truck"] = int(scores[index, 1] - scores[index, 9])
        row["top1_minus_top2"] = int(np.partition(scores[index], -2)[-1] - np.partition(scores[index], -2)[-2])
        row["formal_ten_prediction"] = int(predictions["formal_ten"][index])
        row["road_small_prediction"] = int(predictions["road_small"][index])
        row["old_vehicle_head_prediction"] = int(predictions["old_vehicle_head"][index])
        row["always_car_prediction"] = int(predictions["always_car"][index])
        row["road_vote_car"] = int(votes[index, 0])
        row["road_vote_truck"] = int(votes[index, 1])
        row["road_vote_other"] = int(votes[index, 2])
        row.update({f"score_{name}": int(value) for name, value in zip(CLASSES, scores[index])})
        for method in methods:
            row[f"{method}_reported_vehicle"] = int(row[f"{method}_prediction"] in (1, 9))
    write_csv(output, rows)
    np.savez_compressed(cache, features=features, scores=scores, votes=votes, images=images,
                        frame_ids=np.asarray([row["frame_id"] for row in rows]),
                        candidate_indices=np.asarray([row["candidate_index"] for row in rows]))
    metadata_path.write_text(json.dumps(dict(source_sha256=source_hashes, selected_boxes=len(rows),
        background_boxes=sum(row["background"] for row in rows),
        foreground_car_truck_boxes=sum(row["foreground_car_truck"] for row in rows),
        foreground_other_boxes=sum(row["foreground_other"] for row in rows),
        detector_forward_calls=0, classifier_scope="one local frozen INT8 forward per valid saved formal choice",
        final_group_used_for_fitting=False), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(selected=len(rows), background=sum(row["background"] for row in rows),
                         foreground_car_truck=sum(row["foreground_car_truck"] for row in rows),
                         foreground_other=sum(row["foreground_other"] for row in rows)), ensure_ascii=False))


if __name__ == "__main__":
    main()
