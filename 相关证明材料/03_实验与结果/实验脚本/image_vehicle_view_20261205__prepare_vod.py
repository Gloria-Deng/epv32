"""Prepare direction-labeled vehicle images for training and disjoint-source checks."""

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image


LOCATOR = Path(__file__).resolve().parents[1] / "image_vehicle_locator_20261205"
sys.path.insert(0, str(LOCATOR))
from reference_locator import ReferenceLocator
from subject_detail import detail
from vehicle_locator import ORDINARY, decoded_rgb, frame, selected_view, with_context


CLASS_LABELS = {0: 1, 1: 1, 2: 1, 6: 9, 7: 9, 8: 9}
DIRECTIONS = ("back", "side", "front")


def objects(content):
    for line in content.decode("ascii").splitlines():
        category, *xywh = line.split()
        yield int(category), tuple(map(float, xywh))


def subject(boxes, size):
    width, height = size
    side = min(width, height)
    x_start, y_start = (width - side) / 2, (height - side) / 2
    sizes = []
    for category, (x, y, w, h) in boxes:
        left, top = (x - w / 2) * width, (y - h / 2) * height
        right, bottom = (x + w / 2) * width, (y + h / 2) * height
        a = max(left, x_start)
        b = max(top, y_start)
        c = min(right, x_start + side)
        d = min(bottom, y_start + side)
        area = max(c - a, 0.) * max(d - b, 0.)
        sizes.append((area, category, (a, b, c, d), (right - left) * (bottom - top)))
    if not sizes:
        return None
    visible, category, box, extent = max(sizes)
    if category not in CLASS_LABELS or visible < max(.006 * side * side, .75 * extent):
        return None
    if any(other // 3 != category // 3 and area > visible * .55 for area, other, _, _ in sizes):
        return None
    return category, box


def annotated_box(box, size):
    width, height = size
    side = min(size)
    left, top, right, bottom = box
    return ((left + right - width + side) / (2 * side),
            (top + bottom - height + side) / (2 * side),
            (right - left) / side, (bottom - top) / side, 1.)


def views(photo, box, locator):
    scene = frame(photo, ORDINARY)
    estimate = locator.locate_box(photo)
    x, y, w, h, conf = estimate
    crop = selected_view((x, y, max(w, h), conf), 1.35, .45)
    return {
        "ordinary": scene,
        "context": with_context(photo, crop, scene, 26),
        "detail": detail(photo, estimate),
        "marked": detail(photo, annotated_box(box, photo.size)),
    }


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cars", type=int, default=840)
    parser.add_argument("--trucks", type=int, default=620)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(58177)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    counts = Counter()
    direction_counts = Counter()
    pictures = defaultdict(list)
    records = []
    with ZipFile(args.archive) as archive:
        annotations = sorted(name for name in archive.namelist() if name.endswith(".txt"))
        image_names = set(archive.namelist())
        wanted = {1: args.cars, 9: args.trucks}
        for index in generator.permutation(len(annotations)):
            name = annotations[index]
            items = list(objects(archive.read(name)))
            eligible = {CLASS_LABELS[category] for category, _ in items if category in CLASS_LABELS}
            if not any(counts[label] < wanted[label] for label in eligible):
                continue
            counterpart = name.removesuffix(".txt") + ".jpg"
            if counterpart not in image_names:
                continue
            with archive.open(counterpart) as stored, Image.open(stored) as source:
                marked = subject(items, source.size)
                if not marked:
                    continue
                category, box = marked
                label = CLASS_LABELS[category]
                if counts[label] >= wanted[label]:
                    continue
                # Retain minority directions without equalizing the ordinary training sample.
                if direction_counts[category] >= round(wanted[label] * .58):
                    continue
                photo = decoded_rgb(source)
                for name, image in views(photo, box, locator).items():
                    pictures[name].append(image)
            x0, y0, x1, y1 = box
            counts[label] += 1
            direction_counts[category] += 1
            records.append(dict(photo=Path(counterpart).name, label=label, direction=DIRECTIONS[category % 3],
                                x0=x0, y0=y0, x1=x1, y1=y1))
            if len(records) % 200 == 0:
                print("VOD photos", len(records), dict(counts), flush=True)
            if counts == wanted:
                break
    print("VOD photos", len(records), dict(direction_counts), flush=True)
    write(args.out / "training.csv", records)
    np.savez_compressed(args.out / "training.npz", labels=[x["label"] for x in records],
                        directions=[x["direction"] for x in records],
                        **{key: np.stack(stack) for key, stack in pictures.items()})


if __name__ == "__main__":
    main()
