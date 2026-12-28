"""Build a disjoint full-photo COCO check with annotated visible subject sizes."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from cifar_pixels import area_pixels, quantized_pixels
from diagnose_cifar_transfer import raw_images, table
from eval_cifar_board import image_features
from prepare_cifar_coco import LABELS, SOURCE, intersects
from prepare_cifar_shift import matches_source, normalize, small_rgb

FOCUS = {name: LABELS[name] for name in ("car", "cat", "dog", "truck")}


def collect_items(document, omitted, cap):
    categories = {row["id"]: row["name"] for row in document["categories"] if row["name"] in FOCUS}
    annotations = defaultdict(list)
    for row in document["annotations"]:
        if row["category_id"] in categories and not row["iscrowd"]:
            annotations[row["image_id"]].append(row)
    groups = defaultdict(list)
    for image in document["images"]:
        identity = image["id"]
        if identity in omitted or not annotations[identity]:
            continue
        w, h = image["width"], image["height"]
        size = min(w, h)
        left, top = (w - size) / 2, (h - size) / 2
        crop = (left, top, left + size, top + size)
        retained = [(intersects(row["bbox"], crop), row) for row in annotations[identity]]
        area, subject = max(retained, key=lambda item: item[0])
        category = categories[subject["category_id"]]
        x, y, box_w, box_h = subject["bbox"]
        if area < .85 * box_w * box_h or area < .016 * size**2:
            continue
        if any(overlap > .3 * area and row["category_id"] != subject["category_id"] for overlap, row in retained):
            continue
        ratio = area / size**2
        offset = max(abs(x + box_w / 2 - w / 2), abs(y + box_h / 2 - h / 2)) / size
        group = "small" if ratio <= .15 else "large"
        groups[(category, group)].append(dict(photo_id=identity, filename=image["file_name"], category=category,
                                             label=FOCUS[category], group=group, area=round(ratio, 6),
                                             offset=round(offset, 6), visible=round(area / (box_w * box_h), 6)))
    chooser = np.random.default_rng(20261257)
    records = []
    for label in FOCUS:
        for group in ("small", "large"):
            entries = sorted(groups[label, group], key=lambda row: row["photo_id"])
            order = chooser.permutation(len(entries))
            records.extend(entries[i] for i in order[:cap])
    return records


def image_pixels(row, raw_dir):
    path = raw_dir / row["filename"]
    if not path.is_file():
        for attempt in range(3):
            try:
                with urlopen(SOURCE + path.name, timeout=20) as source:
                    data = source.read()
                with Image.open(BytesIO(data)) as photo:
                    photo.verify()
                path.write_bytes(data)
                break
            except OSError:
                if attempt == 2:
                    raise
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
        pixels = np.asarray(ImageOps.fit(photo, (32, 32), method=Image.Resampling.LANCZOS))
    expected = quantized_pixels(area_pixels(pixels.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
    np.testing.assert_array_equal(expected, image_features(path, 12))
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--omit", type=Path, nargs="+", required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--cap", type=int, default=100)
    args = parser.parse_args()
    omitted = set()
    for path in args.omit:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            key = next(name for name in ("image_id", "coco_image_id") if name in rows.fieldnames)
            omitted.update(int(row[key]) for row in rows)
    document = json.loads(args.annotations.read_bytes())
    records = collect_items(document, omitted, args.cap)
    print("Previously unused whole photos:", len(records), flush=True)
    raw = args.out / "original"
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        images = np.stack(list(pool.map(partial(image_pixels, raw_dir=raw), records)))
    inventory = [small_rgb(raw_images(path)[0].transpose(0, 2, 3, 1)) for path in args.against]
    known = np.concatenate(inventory)
    duplicate = matches_source(small_rgb(images), normalize(known), normalize(known[:, :, ::-1]))
    retained = ~duplicate
    for row, used in zip(records, retained, strict=True):
        row["used"] = int(used)
    table(args.out / "full_scene_photos.csv", records)
    np.savez_compressed(args.out / "full_scene.npz", images=images[retained],
                        labels=np.asarray([row["label"] for row in records])[retained],
                        photo_ids=np.asarray([row["photo_id"] for row in records])[retained],
                        groups=np.asarray([row["group"] for row in records])[retained])
    for label in FOCUS:
        for group in ("small", "large"):
            print(label, group, sum(row["category"] == label and row["group"] == group and row["used"]
                                    for row in records))
    print(int(retained.sum()), "photos; normal upload and batch each generate identical 12x12 inputs")


if __name__ == "__main__":
    main()
