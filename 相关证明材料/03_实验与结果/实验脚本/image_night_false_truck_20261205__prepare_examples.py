"""Match localized vehicle crops to labels before using them for training."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / name) for name in (
    "image_vehicle_selection_20261205", "image_night_vehicle_20261205")]
from compare_selection import (AERIAL_INPUT, VisDroneLocator, aerial_detail, decoded_rgb,
                               development, geometries, normal_box, read, render, save, write)
from aerial_selection import REQUESTED_EVIDENCE, TARGET_COLUMN
from traffic_night import CLASSES


def traffic_targets(path, photo_size):
    record = json.loads(path.read_text(encoding="utf-8"))
    targets = []
    for region in record["shapes"]:
        points = np.asarray(region["points"], dtype=float)
        low, high = points.min(axis=0), points.max(axis=0)
        label = CLASSES.get(region["label"])
        box = normal_box((*low, *(high - low)), photo_size)
        if label is not None:
            targets.append((label, box))
    return targets


def matched_target(proposal, targets):
    best, best_overlap = None, 0.
    for index, (_, box) in enumerate(targets):
        covered, contains_center = geometries(box, proposal, .20)
        if not contains_center:
            continue
        area = box[2] * box[3]
        intersection = covered * area
        overlap = intersection / (area + proposal[2] * proposal[3] - intersection)
        if overlap > best_overlap:
            best, best_overlap = index, overlap
    return best, best_overlap


def training_views(traffic, locator, directory):
    training_photos = {row["photo"]: row["group"] for row in read(traffic / "photos.csv")
                       if row["partition"] == "train"}
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261205)
    rows, marked, jittered, localized = [], [], [], []
    for name, group in sorted(training_photos.items()):
        path = traffic / "photos" / name
        with Image.open(path) as opened:
            photo = decoded_rgb(opened)
            targets = traffic_targets(path.with_suffix(".json"), photo.size)
            boxes, scores, types = locator.vehicle_candidates(photo, AERIAL_INPUT)
            picked = {}
            for i in np.flatnonzero(scores >= .20):
                proposal = (*boxes[i], scores[i])
                index, overlap = matched_target(proposal, targets)
                if overlap < .38:
                    continue
                label = targets[index][0]
                if label not in (1, 9):
                    continue
                truck_score = types[i, TARGET_COLUMN["truck"]]
                supported = truck_score >= REQUESTED_EVIDENCE[0] and truck_score >= REQUESTED_EVIDENCE[1] * scores[i]
                key = (bool(supported and label == 1), scores[i], overlap)
                if index not in picked or key > picked[index][0]:
                    picked[index] = (key, proposal)
            count = Counter()
            for index in sorted(picked, key=lambda i: picked[i][0], reverse=True):
                label, (x, y, width, height) = targets[index]
                if count[label] == 6:
                    continue
                score, proposal = picked[index]
                cx, cy = x + width / 2, y + height / 2
                offsets = rng.uniform(-.15, .15, 2) * (width, height)
                scale = rng.uniform(.80, 1.21, 2) * (width, height)
                marked.append(aerial_detail(photo, (cx, cy, width, height, 1.), .20))
                jittered.append(aerial_detail(photo, (cx + offsets[0], cy + offsets[1], *scale, 1.), .20))
                localized.append(aerial_detail(photo, proposal, .20))
                count[label] += 1
                rows.append(dict(group=group, photo=name, label=label, car_with_truck_support=int(score[0]),
                                 overlap=round(score[2], 5)))
    write(directory / "order.csv", rows)
    np.savez_compressed(directory / "inputs.npz", marked=marked, jittered=jittered, localized=localized,
                        labels=[row["label"] for row in rows])
    print("Paired training regions", len(rows), Counter(row["label"] for row in rows), flush=True)


def development_views(night, previous, uavdt, locator, directory):
    files = development(night, previous, uavdt)
    for path, targets in files.items():
        if targets[0][0]["source"] != "TrafficNight":
            continue
        with Image.open(path) as opened:
            has_truck = int(any(label in (5, 6, 9) for label, _ in
                                traffic_targets(path.with_suffix(".json"), opened.size)))
        for row, _ in targets:
            row["trucks_visible"] = has_truck
    save(directory, *render(locator, files, (("auto", "auto"),),
                            (("requested", REQUESTED_EVIDENCE),), True))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("night", "previous", "uavdt", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    locator = VisDroneLocator(args.model, directml_device=args.device, input_size=AERIAL_INPUT)
    training_views(args.night / "traffic", locator, args.out / "training")
    development_views(args.night, args.previous, args.uavdt, locator, args.out / "development")


if __name__ == "__main__":
    main()
