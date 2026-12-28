"""Collect additional disjoint Open Images photos with small and large subjects."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from cifar_pixels import area_pixels, quantized_pixels
from diagnose_cifar_transfer import raw_images, table
from eval_cifar_board import image_features
from prepare_cifar_robust_sources import FOCUS, OPEN_IMAGES, flickr_id, related_coco_photos, visible_boxes
from prepare_cifar_shift import matches_source, normalize, small_rgb


def normalized_area(box):
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0)


def catalog(classes, boxes, labels=FOCUS):
    with classes.open(encoding="utf-8-sig", newline="") as source:
        ids = {identifier: name for identifier, name in csv.reader(source) if name in labels}
    targets = defaultdict(list)
    with boxes.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = ids.get(row["LabelName"])
            if not name or any(row[flag] == "1" for flag in ("IsGroupOf", "IsDepiction", "IsInside")):
                continue
            x0, x1, y0, y1 = (float(row[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
            box = (x0, y0, x1, y1)
            if normalized_area(box) >= .009:
                targets[row["ImageID"]].append((name, box))
    return targets


def get_photo(identity, boxes, raw, split):
    path = raw / f"{identity}.jpg"
    if not path.is_file():
        for failure in range(3):
            try:
                with urlopen(f"{OPEN_IMAGES}{split}/{path.name}", timeout=20) as response:
                    payload = response.read()
                with Image.open(BytesIO(payload)) as photo:
                    photo.verify()
                path.write_bytes(payload)
                break
            except OSError:
                if failure == 2:
                    return None
    with Image.open(path) as source:
        if source.getexif().get(274, 1) != 1:
            return None
        ranked = visible_boxes(boxes[identity], *source.size)
        area, original_area, label = ranked[0]
        square = min(source.size) ** 2
        if area < max(.85 * original_area, .016 * square):
            return None
        if any(other != label and other_area > .30 * area for other_area, _, other in ranked[1:]):
            return None
        picture = ImageOps.fit(source.convert("RGB"), (32, 32), method=Image.Resampling.LANCZOS)
        pixels = np.asarray(picture)
    expected = quantized_pixels(area_pixels(pixels.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
    np.testing.assert_array_equal(expected, image_features(path, 12))
    return label, area / square, pixels


def evaluate(args):
    targets = catalog(args.classes, args.boxes, args.labels)
    groups = defaultdict(list)
    known = related_coco_photos(args.coco_metadata)
    for archive in args.omit:
        with archive.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                known.update((row["open_images_id"], row["source_photo_id"]))
    with args.metadata.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            identity = row["ImageID"]
            if identity not in targets or identity in known:
                continue
            photo_id = flickr_id(row["OriginalLandingURL"]) or flickr_id(row["OriginalURL"]) or identity
            if photo_id in known:
                continue
            name, box = max(targets[identity], key=lambda obj: normalized_area(obj[1]))
            groups[name, normalized_area(box) <= .15].append((identity, photo_id))
    rng = np.random.default_rng(20261259)
    output, photos = [], []
    known_pictures = np.concatenate([small_rgb(raw_images(path)[0].transpose(0, 2, 3, 1)) for path in args.against])
    originals, mirrors = normalize(known_pictures), normalize(known_pictures[:, :, ::-1])
    raw = args.out / "open_original"
    raw.mkdir(parents=True, exist_ok=True)
    loader = partial(get_photo, boxes=targets, raw=raw, split=args.split)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for category in args.labels:
            amounts = {"small": 0, "large": 0}
            lists = [groups[category, size] for size in (True, False)]
            candidates = [[items[i] for i in rng.permutation(len(items))] for items in lists]
            cursor = [0, 0]
            while min(amounts.values()) < args.count:
                waiting = [i for i in range(2) if cursor[i] < len(candidates[i])]
                if not waiting:
                    break
                index = min(waiting, key=lambda i: amounts[("small", "large")[i]])
                batch = candidates[index][cursor[index]:cursor[index]+24]
                cursor[index] += len(batch)
                decoded = [((identity, source), result)
                           for (identity, source), result in zip(batch, pool.map(loader, [item[0] for item in batch]), strict=True)
                           if result is not None and result[0] == category and source not in known]
                if not decoded:
                    continue
                similar = matches_source(small_rgb(np.stack([res[2] for _, res in decoded])), originals, mirrors)
                for ((identity, source), (label, coverage, pixels)), copied in zip(decoded, similar, strict=True):
                    group = "small" if coverage <= .15 else "large"
                    if copied or amounts[group] == args.count or source in known:
                        continue
                    known.add(source)
                    amounts[group] += 1
                    photos.append(pixels)
                    output.append(dict(open_images_id=identity, source_photo_id=source, label=FOCUS[label],
                                       category=label, group=group, area=round(coverage, 6)))
            print(category, amounts, flush=True)
    table(args.out / "open_full_scene_photos.csv", output)
    np.savez_compressed(args.out / "open_full_scene.npz", images=np.stack(photos),
                        labels=np.asarray([row["label"] for row in output]),
                        groups=np.asarray([row["group"] for row in output]),
                        photo_ids=np.asarray([row["open_images_id"] for row in output]))
    print(len(photos), "photos generated identical ordinary and batch 12x12 inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("classes","boxes","metadata","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("omit","against","coco-metadata"):
        parser.add_argument("--"+name, type=Path, nargs="+", required=True)
    parser.add_argument("--count", type=int, default=72)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--labels", choices=tuple(FOCUS), nargs="+", default=tuple(FOCUS))
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate(args)


if __name__ == "__main__":
    main()
