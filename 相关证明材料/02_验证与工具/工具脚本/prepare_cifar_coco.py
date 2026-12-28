"""Prepare held COCO object crops and a disjoint masked background comparison."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw


LABELS = {"airplane": 0, "car": 1, "bird": 2, "cat": 3, "dog": 5, "truck": 9}
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
RESIZE = Image.Resampling.LANCZOS


def intersects(box, crop):
    x, y, width, height = box
    left, top, right, bottom = crop
    return max(0, min(x+width, right)-max(x, left)) * max(0, min(y+height, bottom)-max(y, top))


def center_on_object(box, width, height):
    x, y, w, h = box
    size = min(width, height, int(np.ceil(max(w, h) * 1.58)))
    left = min(max(0, int(x + (w-size)/2)), width-size)
    top = min(max(0, int(y + (h-size)/2)), height-size)
    return left, top, left+size, top+size


def select(document, maximum_test, maximum_diagnostic):
    labels = {row["id"]: row["name"] for row in document["categories"] if row["name"] in LABELS}
    by_image = defaultdict(list)
    for row in document["annotations"]:
        if row["category_id"] in labels:
            by_image[row["image_id"]].append(row)
    groups = defaultdict(list)
    for img in sorted(document["images"], key=lambda row: row["id"]):
        nearby = by_image[img["id"]]
        if not nearby:
            continue
        chosen = max(nearby, key=lambda row: row["area"])
        box = chosen["bbox"]
        if chosen["iscrowd"] or not isinstance(chosen["segmentation"], list) or min(box[2:]) < 35:
            continue
        crop = center_on_object(box, img["width"], img["height"])
        if intersects(box, crop) < .86 * box[2] * box[3]:
            continue
        if not .07 <= chosen["area"] / (crop[2]-crop[0])**2 <= .72:
            continue
        if any(row["category_id"] != chosen["category_id"]
               and intersects(row["bbox"], crop) >= .35*chosen["area"] for row in nearby):
            continue
        groups[labels[chosen["category_id"]]].append((img, chosen, crop))
    rng = np.random.default_rng(20261205)
    partitions = {"diagnostic": [], "test": []}
    for name in LABELS:
        order = rng.permutation(len(groups[name]))
        diagnostic = min(len(order)//3, maximum_diagnostic)
        partitions["diagnostic"] += [groups[name][i] for i in order[:diagnostic]]
        partitions["test"] += [groups[name][i] for i in order[diagnostic:diagnostic+maximum_test]]
    return partitions, labels


def load_case(item, images, source=SOURCE):
    image, annotation, crop = item
    path = images / image["file_name"]
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(source + image["file_name"], timeout=16) as response:
                    content = response.read()
                with Image.open(BytesIO(content)) as photo:
                    photo.verify()
                path.write_bytes(content)
                break
            except OSError:
                if attempt == 2:
                    raise
    with Image.open(path) as source:
        crop_rgb = np.asarray(source.convert("RGB").crop(crop).resize((32, 32), RESIZE))
    mask = Image.new("L", (image["width"], image["height"]))
    polygon = ImageDraw.Draw(mask)
    for part in annotation["segmentation"]:
        polygon.polygon(list(zip(part[::2], part[1::2], strict=True)), fill=255)
    crop_mask = np.asarray(mask.crop(crop).resize((32, 32), Image.Resampling.BOX)) >= 32
    return crop_rgb, crop_mask


def background_views(images, masks, labels):
    import cv2

    kernel = np.ones((3, 3), dtype=np.uint8)
    exposed = [cv2.dilate(mask.astype(np.uint8), kernel) > 0 for mask in masks]
    cleaned = [cv2.inpaint(image, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
               for image, mask in zip(images, exposed, strict=True)]
    opposite = {0: 2, 2: 0, 1: 9, 9: 1, 3: 5, 5: 3}
    rng = np.random.default_rng(20261206)
    same, other, donors = [], [], []
    for i, (image, mask, label) in enumerate(zip(images, exposed, labels, strict=True)):
        own = np.flatnonzero((labels == label) & (np.arange(len(labels)) != i))
        rival = np.flatnonzero(labels == opposite[label])
        a, b = int(rng.choice(own)), int(rng.choice(rival))
        same.append(np.where(mask[:, :, None], image, cleaned[a]))
        other.append(np.where(mask[:, :, None], image, cleaned[b]))
        donors.append((a, b))
    return np.stack(same), np.stack(other), donors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-per-class", type=int, default=48)
    parser.add_argument("--diagnostic-per-class", type=int, default=18)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    local_images = args.out / "coco_images"
    local_images.mkdir(parents=True, exist_ok=True)
    document = json.loads(args.annotations.read_text(encoding="utf-8"))
    groups, names = select(document, args.test_per_class, args.diagnostic_per_class)
    manifest = []
    for role, items in groups.items():
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            loaded = list(pool.map(lambda item: load_case(item, local_images), items))
        images, masks = map(np.stack, zip(*loaded, strict=True))
        ids = np.asarray([row[0]["id"] for row in items])
        labels = np.asarray([LABELS[names[row[1]["category_id"]]] for row in items], dtype=np.int64)
        extra = {}
        donors = [("", "")] * len(items)
        if role == "diagnostic":
            same, other, owners = background_views(images, masks, labels)
            donors = [(int(ids[a]), int(ids[b])) for a, b in owners]
            extra.update(same_category_background=same, other_category_background=other)
        np.savez_compressed(args.out / f"coco_{role}.npz", images=images, labels=labels, ids=ids, **extra)
        for (image, annotation, crop), mask, (same_from, other_from) in zip(items, masks, donors, strict=True):
            manifest.append((role, image["id"], names[annotation["category_id"]], *crop,
                             int(mask.sum()), same_from, other_from))
        print(role, len(items), dict(zip(*np.unique(labels, return_counts=True), strict=True)), flush=True)
    with (args.out / "coco_partition.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("purpose", "image_id", "label", "left", "top", "right", "bottom",
                        "foreground_pixels_32x32", "same_background_id", "other_background_id"))
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
