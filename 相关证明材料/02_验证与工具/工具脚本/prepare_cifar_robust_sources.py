"""Create masked COCO training views and a separate whole-photo Open Images test."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from prepare_cifar_coco import LABELS, load_case, select


COCO_TRAIN = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com/"
FOCUS = {"Car": 1, "Cat": 3, "Dog": 5, "Truck": 9}


def gather_coco(args):
    import cv2

    document = json.loads(args.annotations.read_bytes())
    partitions, labels = select(document, args.train_per_class, args.dev_per_class)
    del document
    folder = args.out / "coco_train_images"
    folder.mkdir(exist_ok=True)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for kind, mode in (("train", "test"), ("dev", "diagnostic")):
        items = partitions[mode]
        with ThreadPoolExecutor(args.workers) as executor:
            records = list(executor.map(partial(load_case, images=folder, source=COCO_TRAIN), items))
        images, masks = map(np.stack, zip(*records, strict=True))
        classes = np.asarray([LABELS[labels[ann["category_id"]]] for _, ann, _ in items], dtype=np.int64)
        ids = np.asarray([image["id"] for image, _, _ in items])
        extras = {}
        if kind == "train":
            masks = np.stack([cv2.dilate(mask.astype(np.uint8), kernel) for mask in masks])
            clean = np.stack([cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
                              for image, mask in zip(images, masks, strict=True)])
            extras.update(masks=masks.astype(bool), clean_backgrounds=clean)
        np.savez_compressed(args.out / f"coco_{kind}.npz", images=images, labels=classes, ids=ids, **extras)
        print(kind, dict(zip(*np.unique(classes, return_counts=True), strict=True)), flush=True)


def flickr_id(url):
    landing = re.search(r"/photos/[^/]+/(\d+)(?:/|$)", url)
    image = re.search(r"/(\d+)_[0-9a-f]+", url)
    match = landing or image
    return match[1] if match else None


def related_coco_photos(paths):

    ids = set()
    for path in paths:
        with path.open("rb") as file:
            document = json.load(file)
        ids.update(flickr_id(image.get("flickr_url", "")) for image in document["images"])
        del document
    ids.discard(None)
    return ids


def target_boxes(classes, boxes):
    with classes.open(newline="", encoding="utf-8-sig") as file:
        names = {mid: name for mid, name in csv.reader(file) if name in FOCUS}
    candidates = defaultdict(list)
    with boxes.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = names.get(row["LabelName"])
            if name is None or any(row[key] == "1" for key in ("IsGroupOf", "IsDepiction", "IsInside")):
                continue
            x0, x1, y0, y1 = (float(row[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
            if (x1-x0)*(y1-y0) >= .07:
                candidates[row["ImageID"]].append((name, (x0, y0, x1, y1)))
    return candidates


def visible_boxes(boxes, width, height):
    side = min(width, height)
    left, top = (width-side)/2, (height-side)/2
    result = []
    for name, (x0, y0, x1, y1) in boxes:
        x0, x1, y0, y1 = x0*width, x1*width, y0*height, y1*height
        raw = (x1-x0)*(y1-y0)
        visible = max(0, min(x1, left+side)-max(x0, left))*max(0, min(y1, top+side)-max(y0, top))
        result.append((visible, raw, name))
    return sorted(result, reverse=True)


def evaluate_photo(image_id, boxes, directory, split):
    path = directory / f"{image_id}.jpg"
    for attempt in range(3):
        try:
            if not path.exists():
                with urlopen(f"{OPEN_IMAGES}{split}/{path.name}", timeout=20) as response:
                    data = response.read()
                with Image.open(BytesIO(data)) as photo:
                    photo.verify()
                path.write_bytes(data)
            with Image.open(path) as photo:
                ranked = visible_boxes(boxes[image_id], *photo.size)
                visible, raw, name = ranked[0]
                side = min(photo.size)
                if visible < max(.80*raw, .10*side**2):
                    return None
                if any(other != name and area >= .40*visible for area, _, other in ranked[1:]):
                    return None
                rgb = np.asarray(ImageOps.fit(photo.convert("RGB"), (32, 32), method=Image.Resampling.LANCZOS))
                return tuple(photo.size), visible / side**2, name, rgb
        except OSError:
            if attempt == 2:
                raise


def gather_open_images(args):
    boxes = target_boxes(args.classes, args.boxes)
    known = related_coco_photos(args.exclude_coco)
    for manifest in args.exclude_open_images:
        with manifest.open(newline="", encoding="utf-8") as file:
            known.update(row["source_photo_id"] for row in csv.DictReader(file))
    eligible = defaultdict(list)
    with args.metadata.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            if image_id not in boxes:
                continue
            source = flickr_id(row["OriginalLandingURL"]) or flickr_id(row["OriginalURL"])
            if source in known:
                continue
            dominant, _ = max(boxes[image_id], key=lambda item: (item[1][2]-item[1][0])*(item[1][3]-item[1][1]))
            eligible[dominant].append((image_id, source or image_id))
    photos, results, seen = [], [], set()
    rng = np.random.default_rng(20261257)
    folder = args.out / f"open_{args.split}_images"
    folder.mkdir(exist_ok=True)
    loader = partial(evaluate_photo, boxes=boxes, directory=folder, split=args.split)
    with ThreadPoolExecutor(args.workers) as pool:
        for category in FOCUS:
            candidates = [eligible[category][i] for i in rng.permutation(len(eligible[category]))]
            count = 0
            for start in range(0, len(candidates), 32):
                group = candidates[start:start+32]
                for (image_id, source), result in zip(group, pool.map(loader, [row[0] for row in group]), strict=True):
                    if result is None or source in seen:
                        continue
                    shape, fraction, label, pixels = result
                    if label != category:
                        continue
                    photos.append(pixels)
                    results.append((image_id, source, FOCUS[label], *shape, round(fraction, 6)))
                    seen.add(source)
                    count += 1
                    if count == args.per_class:
                        break
                if count == args.per_class:
                    break
            print(category, count, flush=True)
    with (args.out / "open_images_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("open_images_id", "source_photo_id", "label", "width", "height", "crop_coverage"))
        writer.writerows(results)
    np.savez_compressed(args.out / "open_images_test.npz", images=np.stack(photos),
                        labels=np.asarray([row[2] for row in results]), ids=np.asarray([row[0] for row in results]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    coco = sub.add_parser("coco")
    coco.add_argument("--annotations", type=Path, required=True)
    coco.add_argument("--train-per-class", type=int, default=320)
    coco.add_argument("--dev-per-class", type=int, default=75)
    oid = sub.add_parser("open-images")
    for name in ("classes", "boxes", "metadata"):
        oid.add_argument("--" + name, type=Path, required=True)
    oid.add_argument("--exclude-coco", type=Path, nargs="+", required=True)
    oid.add_argument("--exclude-open-images", type=Path, nargs="*", default=[])
    oid.add_argument("--split", choices=("test", "validation"), default="test")
    oid.add_argument("--per-class", type=int, default=128)
    for command in (coco, oid):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (gather_coco if args.command == "coco" else gather_open_images)(args)


if __name__ == "__main__":
    main()
