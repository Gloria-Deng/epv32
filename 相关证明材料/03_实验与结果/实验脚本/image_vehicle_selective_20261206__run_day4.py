#!/usr/bin/env python3
"""Day 4: a three-result integer rule (car / truck / hand back to generic ten-class)
on real locator boxes versus annotated boxes.

Every frame runs through the deployed crop entry (aerial_region, training-aligned)
twice: once with the locator's chosen rectangle, once with the annotated rectangle.
The decision rule reads only inference-time signals (the delivered head vote).
The threshold is selected once on the development frames; held-out frames are
reported at that threshold.  Nothing is deployed."""
from __future__ import annotations

import csv
import sys
import tarfile
from collections import defaultdict
from io import BytesIO
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"),
                str(ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205"),
                str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
LOCATOR_STUDY = ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205"
STUDY = ROOT / "03_实验与结果/results/bench/image_vehicle_selective_20261206"
TRAFFIC_ROOT = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic")
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
READOUT = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz"
GENERIC_MODEL = ROOT / "03_实验与结果/results/bench/cifar10x10_20261204"

from train_cifar_int8 import forward_int8
from train_cifar_multiview import read_bundle
from train_truck_diverse_retained import as_pixels
from tools.cifar_quadrants import quadrant_features, scores_from_features
from eval_cifar_board import image_features
from eval_cifar_flip import classify, image_reference
from vehicle_locator import decoded_rgb
from aerial_crop import AERIAL_CONFIDENCE, aerial_detail, aerial_region


def main() -> None:
    model = read_bundle(MODEL)
    generic_size, generic_reference = image_reference(GENERIC_MODEL, True)
    with np.load(READOUT, allow_pickle=False) as stored:
        weight, bias = stored["weight"], stored["bias"]

    frames = defaultdict(list)
    for row in csv.DictReader(open(LOCATOR_STUDY / "aerial_locator.csv", encoding="utf-8-sig")):
        frames[(row["source"], row["split"], row["photo"])].append(row)

    photo_meta = {}
    for row in csv.DictReader(open(TRAFFIC_ROOT / "photos.csv", encoding="utf-8-sig")):
        key = "|".join((row["group"], row["frame"], row["photo"], row["target"], row["label"]))
        photo_meta[key] = row

    mio_boxes = defaultdict(list)
    mio_members = {}
    tar = tarfile.open(MIO_TAR, "r:")
    for line in tar.extractfile("MIO-TCD-Localization/gt_train.csv").read().decode().splitlines():
        parts = line.split(",")
        if len(parts) >= 6:
            mio_boxes[parts[0] + ".jpg"].append((parts[1], *(int(v) for v in parts[2:6])))
    for member in tar.getmembers():
        name = Path(member.name).name
        if name in mio_boxes and member.name.endswith(".jpg"):
            mio_members[name] = member

    records = []
    for (source, split, photo_name), boxes in sorted(frames.items()):
        annotations = []  # (label, pixel rectangle)
        if source == "traffic":
            photo_path = TRAFFIC_ROOT / "photos" / boxes[0]["photo"]
            with Image.open(photo_path) as opened:
                width, height = decoded_rgb(opened).size
            for b in boxes:
                parts = b["box_id"].split("|")
                key = "|".join((parts[1], parts[3], parts[4],
                                parts[6].split("=", 1)[1], parts[7].split("=", 1)[1]))
                meta = photo_meta[key]
                annotations.append((int(b["label"]),
                                    (float(meta["x"]) * width, float(meta["y"]) * height,
                                     float(meta["width"]) * width, float(meta["height"]) * height)))
        else:
            payload = tar.extractfile(mio_members[photo_name]).read()
            with Image.open(BytesIO(payload)) as opened:
                image = decoded_rgb(opened)
                width, height = image.size
                span = min(width, height)
                left0, top0 = (width - span) / 2, (height - span) / 2
            best = None
            for kind, x0, y0, x1, y1 in mio_boxes[photo_name]:
                overlap = max(0., min(x1, left0 + span) - max(x0, left0)) * \
                    max(0., min(y1, top0 + span) - max(y0, top0))
                if best is None or overlap > best[0]:
                    best = (overlap, kind, x0, y0, x1, y1)
            _, kind, x0, y0, x1, y1 = best
            label = 9 if kind in {"articulated_truck", "single_unit_truck"} else 1
            annotations.append((label, (x0, y0, x1 - x0, y1 - y0)))
            photo_path = BytesIO(payload)

        primary_label = annotations[0][0]
        raw = image_features(photo_path, generic_size)[None]
        _, _, _, _, generic = classify(raw, np.arange(1), lambda batch, ids, phase: generic_reference(batch), 10)
        generic_pred = int(generic[0].argmax())
        with Image.open(photo_path) as opened:
            photo = decoded_rgb(opened)
            b0 = boxes[0]
            estimate = tuple(float(b0[k]) for k in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"))
            variants = [("locator_box", primary_label, True, aerial_detail(photo, estimate, AERIAL_CONFIDENCE))]
            for index, (label, box) in enumerate(annotations):
                variants.append((f"annotated_{index}", label, index == 0, aerial_region(photo, box)))
            for tag, label, primary, prepared in variants:
                pixels = as_pixels(prepared.transpose(2, 0, 1)[None])
                _, layers = forward_int8(pixels.numpy(), model[0], want_layers=True)
                feats = quadrant_features(layers["l2"], include_mean=True)[0]
                scores = scores_from_features(layers["l2"], model[1])[0]
                records.append({
                    "source": source, "split": split, "photo": photo_name, "variant": tag,
                    "label": label, "primary": int(primary), "detections": int(b0["detections"]),
                    "locator_found": int(b0["locator_found"]),
                    "confidence": float(b0["chosen_confidence"]),
                    "vote": int(feats.astype(np.int32) @ weight.astype(np.int32) + bias),
                    "argmax": int(scores.argmax()),
                    "truck_score": int(scores[9]), "car_score": int(scores[1]),
                    "background_max": int(max(v for i, v in enumerate(scores) if i not in (1, 9))),
                    "max_score": int(scores.max()), "min_score": int(scores.min()), "generic_pred": generic_pred,
                })
    tar.close()

    STUDY.mkdir(parents=True, exist_ok=True)
    with (STUDY / "day4_frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("records:", len(records))


if __name__ == "__main__":
    main()
