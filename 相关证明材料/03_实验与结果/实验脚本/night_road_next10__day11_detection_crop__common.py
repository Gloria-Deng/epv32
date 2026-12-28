#!/usr/bin/env python3
"""Shared paths, data access, crop and integer-classification helpers for task 5."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
DAY5 = BENCH / "night_road_next10/day5_crop_aspect"
DAY6 = BENCH / "night_road_next10/day6_int8_candidate"
LOCATOR_DIR = BENCH / "image_vehicle_locator_20261205"
BASE = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
ORDINARY = DAY6 / "ordinary"
DETECTOR = ROOT.parent / "03_开发复现/道路检测类别修正_20261207/epoch2/yolox_road_car2.onnx"
DEV_CANDIDATES = ROOT.parent / "03_开发复现/道路检测类别修正_20261207/epoch2/evaluation/candidates.csv"
DEV_TARGETS = ROOT.parent / "03_开发复现/道路检测类别修正_20261207/epoch2/evaluation/targets.csv"
WORK = Path("E:/codexproject/day11_detection_crop")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MODELS = ("formal", "ordinary", "perturbed")
VIEWS = ("manual_pixel_training", "detector_matched", "detector_auto", "perturbed_train_error")
IOU_THRESHOLD = .50
CANDIDATE_THRESHOLD = .10
CROP_THRESHOLD = .20

sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR_DIR),
                str(BENCH / "road333_search_scale_20261206"), str(BENCH / "road333_tight_crop_20261206")]
from aerial_crop import aerial_detail
from reference_locator import ReferenceLocator
from run_experiment import iou_xywh, normalized_pixels, priority_for, run_variant
from run_tight_crop import direct_training_view
from vehicle_locator import decoded_rgb


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def photo_open(row, members, tar):
    # day-4 prepare_dataset.py copied the original payload bytes here. Prefer
    # the local byte copy when present; otherwise read the original source.
    split = "dev" if row.get("purpose") == "development" or row.get("split") == "dev" else "train"
    cached = Path("E:/codexproject/epv32_yolox_night_20261207/images") / split / f"{row['source']}_{Path(row['photo']).stem}.jpg"
    if cached.is_file():
        with Image.open(cached) as opened:
            return decoded_rgb(opened).copy()
    if row["source"] == "mio":
        payload = tar.extractfile(members[row["photo"]]).read()
        with Image.open(BytesIO(payload)) as opened:
            return decoded_rgb(opened).copy()
    with Image.open(row["image_path"]) as opened:
        return decoded_rgb(opened).copy()


def tar_members(tar):
    return {Path(member.name).name: member for member in tar.getmembers()
            if member.name.endswith(".jpg") and "/train/" in member.name}


def box_xywh(row):
    keys = ("left", "top", "width", "height") if "left" in row else ("corrected_left", "corrected_top", "corrected_width", "corrected_height")
    return tuple(float(row[key]) for key in keys)


def normalized_box(box, size):
    """Original-pixel box to the detector's central-square coordinates."""
    width, height = size
    side = min(width, height)
    square_left, square_top = (width-side)/2, (height-side)/2
    left, top, box_width, box_height = box
    return ((left+box_width/2-square_left)/side, (top+box_height/2-square_top)/side,
            box_width/side, box_height/side)


def pixel_box(norm, size):
    return normalized_pixels(dict(zip(("cx", "cy", "w", "h"), norm)), size)


def detector_view(photo, norm, confidence):
    confidence = float(confidence)
    return aerial_detail(photo, (*map(float, norm), confidence), confidence)


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def dev_frames():
    return [row for row in read_csv(DAY1 / "frames.csv") if row["purpose"] == "development"]


def bundle(model):
    from train_cifar_multiview import read_bundle
    path = {"formal": BASE, "ordinary": ORDINARY, "perturbed": HERE / "perturbed"}[model]
    return read_bundle(path)


def classify(rgb, reference):
    from tools.cifar_pixels import area_pixels, quantized_pixels
    array = np.asarray(rgb)
    pixels = quantized_pixels(area_pixels(array.transpose(0, 3, 1, 2), 12)).transpose(0, 2, 3, 1)
    return pixels, np.asarray(reference(pixels))


def scores_fields(scores):
    return {f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}


def quantile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def distribution(values):
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"count": 0}
    return {"count": int(len(array)), "mean": float(array.mean()), "std": float(array.std()),
            "min": float(array.min()), "p05": quantile(array, 5), "p25": quantile(array, 25),
            "median": quantile(array, 50), "p75": quantile(array, 75), "p95": quantile(array, 95),
            "p99": quantile(array, 99), "max": float(array.max())}
