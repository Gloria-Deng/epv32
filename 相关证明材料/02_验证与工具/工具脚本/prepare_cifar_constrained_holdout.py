"""Prepare strictly disjoint COCO val/train and Open Images holdouts."""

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
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/工具脚本"))

from prepare_cifar_coco import LABELS, center_on_object, intersects  # noqa: E402
from prepare_cifar_robust_sources import (  # noqa: E402
    FOCUS,
    OPEN_IMAGES,
    flickr_id,
    related_coco_photos,
    target_boxes,
    visible_boxes,
)


COCO_SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
COCO_TRAIN_SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
COCO_CLASSES = ("car", "cat", "dog", "truck")
DEFAULT_OUT = Path("E:/codexproject/epv32_constrained_holdout_20261205")
DEFAULT_COCO_ANNOTATIONS = Path("E:/codexproject/epv32_image_20261205/instances_val2017.json")
DEFAULT_COCO_TRAIN = Path("E:/codexproject/epv32_source_robustness_20261205/instances_train2017.json")
DEFAULT_COCO_USED = [
    ROOT / "03_实验与结果/图表与数据表格/image_conv2_20261205__coco_partition.csv",
    ROOT / "03_实验与结果/图表与数据表格/image_robustness_20261205__coco_train_partitions.csv",
]
DEFAULT_OI_CLASSES = Path("E:/codexproject/epv32_source_robustness_20261205/oid_classes.csv")
DEFAULT_OI_BOXES = Path("E:/codexproject/epv32_cross_source_conv2_20261205/oi-test-boxes.csv")
DEFAULT_OI_METADATA = Path("E:/codexproject/epv32_cross_source_conv2_20261205/oi-test-images.csv")
DEFAULT_OI_USED = [
    ROOT / "03_实验与结果/图表与数据表格/image_robustness_20261205__open_images_manifest.csv",
    ROOT / "03_实验与结果/图表与数据表格/image_resolution_20261205__open_images_manifest.csv",
    ROOT / "03_实验与结果/图表与数据表格/image_cross_source_detail_20261205__open_images_manifest.csv",
]


def read_coco_used_ids(paths):
    ids = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):

                for key in ("image_id", "coco_image_id", "same_background_id", "other_background_id"):
                    value = row.get(key)
                    if value:
                        ids.add(int(value))
    return ids


def read_open_images_used(paths):
    ids, sources = set(), set()
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"open_images_id", "source_photo_id"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} must contain open_images_id and source_photo_id")
            for row in reader:
                ids.add(row["open_images_id"])
                sources.add(row["source_photo_id"])
    return ids, sources


def fetch_image(url, path, attempts=3, timeout=30):
    for _ in range(attempts):
        try:
            if path.exists():
                with Image.open(path) as photo:
                    photo.verify()
                return path
            with urlopen(url, timeout=timeout) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as photo:
                photo.verify()
            temporary = path.with_name(path.name + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
            return path
        except (OSError, ValueError):
            if path.exists():
                try:
                    with Image.open(path) as photo:
                        photo.verify()
                except (OSError, ValueError):
                    path.unlink()
            continue
    return None


def coco_candidates(document, excluded_ids, excluded_sources):
    labels = {row["id"]: row["name"] for row in document["categories"] if row["name"] in LABELS}
    by_image = defaultdict(list)
    for row in document["annotations"]:
        if row["category_id"] in labels:
            by_image[row["image_id"]].append(row)

    groups = defaultdict(list)
    stats = defaultdict(int)
    for image in sorted(document["images"], key=lambda row: row["id"]):
        stats["images"] += 1
        if image["id"] in excluded_ids:
            stats["excluded_image_id"] += 1
            continue
        source = flickr_id(image.get("flickr_url", ""))
        if not source:
            stats["missing_source_photo_id"] += 1
            continue
        if source in excluded_sources:
            stats["excluded_source_photo_id"] += 1
            continue
        nearby = by_image[image["id"]]
        if not nearby:
            continue
        chosen = max(nearby, key=lambda row: row["area"])
        box = chosen["bbox"]
        if chosen["iscrowd"] or not isinstance(chosen["segmentation"], list) or min(box[2:]) < 35:
            stats["rejected_crowd_segmentation_or_size"] += 1
            continue
        crop = center_on_object(box, image["width"], image["height"])
        if intersects(box, crop) < .86 * box[2] * box[3]:
            stats["rejected_crop_visibility"] += 1
            continue
        crop_area = (crop[2] - crop[0]) ** 2
        if not .07 <= chosen["area"] / crop_area <= .72:
            stats["rejected_subject_area"] += 1
            continue
        if any(row["category_id"] != chosen["category_id"]
               and intersects(row["bbox"], crop) >= .35 * chosen["area"] for row in nearby):
            stats["rejected_crowding"] += 1
            continue
        name = labels[chosen["category_id"]]
        if name not in COCO_CLASSES:
            stats["dominant_class_not_requested"] += 1
            continue
        groups[name].append((image, chosen, crop, source))
    return groups, stats


def load_coco_case(item, directory, source_base):
    image, annotation, crop, source = item
    path = fetch_image(source_base + image["file_name"], directory / image["file_name"])
    if path is None:
        return None
    try:
        with Image.open(path) as photo:
            pixels = np.asarray(photo.convert("RGB").crop(crop).resize((32, 32), Image.Resampling.LANCZOS))
    except (OSError, ValueError):
        return None
    return pixels, source


def sources_for_used_ids(document, used_ids):
    return {
        source for image in document["images"] if image["id"] in used_ids
        if (source := flickr_id(image.get("flickr_url", "")))
    }


def prepare_coco_document(args, document, title, source_base, cache_name, output_stem,
                          per_class, excluded_ids, excluded_sources, seed):
    groups, stats = coco_candidates(document, excluded_ids, excluded_sources)
    print(f"{title} candidate filtering:", dict(stats), flush=True)
    print(f"{title} eligible candidates:", {name: len(groups[name]) for name in COCO_CLASSES}, flush=True)

    cache = args.out / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    selected, seen_sources = [], set()
    download_failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in COCO_CLASSES:
            order = rng.permutation(len(groups[name]))
            candidates = [groups[name][index] for index in order]
            count = 0
            for start in range(0, len(candidates), 32):
                group = candidates[start:start + 32]
                loaded = pool.map(lambda item: load_coco_case(item, cache, source_base), group)
                for item, record in zip(group, loaded, strict=True):
                    if record is None:
                        download_failures.append(item[0]["id"])
                        continue
                    pixels, source = record
                    if source in seen_sources:
                        continue
                    seen_sources.add(source)
                    selected.append((name, item, pixels))
                    count += 1
                    if count == per_class:
                        break
                if count == per_class:
                    break
            print(f"{title} {name}: {count}/{per_class}", flush=True)

    photos = np.stack([row[2] for row in selected])
    labels = np.asarray([LABELS[row[0]] for row in selected], dtype=np.int64)
    ids = np.asarray([row[1][0]["id"] for row in selected], dtype=np.int64)
    sources = np.asarray([row[1][3] for row in selected], dtype=str)
    manifest = []
    for name, (image, annotation, crop, source), _ in selected:
        crop_area = (crop[2] - crop[0]) ** 2
        manifest.append((
            image["id"], LABELS[name], name, source, image.get("flickr_url", ""), image["file_name"],
            *crop, annotation["area"], crop_area,
            intersects(annotation["bbox"], crop) / (annotation["bbox"][2] * annotation["bbox"][3]),
            annotation["area"] / crop_area,
        ))

    np.savez_compressed(args.out / f"{output_stem}.npz", images=photos, labels=labels, ids=ids,
                        source_photo_ids=sources)
    with (args.out / f"{output_stem}_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "label", "class_name", "source_photo_id", "flickr_url", "file_name",
                         "left", "top", "right", "bottom", "object_area", "crop_area",
                         "crop_visibility", "object_area_fraction"))
        writer.writerows(manifest)

    assert photos.shape == (len(selected), 32, 32, 3) and photos.dtype == np.uint8
    assert len(ids) == len(set(ids.tolist()))
    assert len(sources) == len(set(sources.tolist())) and all(sources)
    assert not set(ids.tolist()) & excluded_ids
    assert not set(sources.tolist()) & excluded_sources
    if download_failures:
        print(f"{title} download failures after retries: {len(download_failures)}; "
              f"first IDs: {download_failures[:10]}", flush=True)
    return {
        "images": photos,
        "labels": labels,
        "ids": ids,
        "source_photo_ids": sources,
        "excluded_ids": excluded_ids,
        "excluded_sources": excluded_sources,
        "download_failures": download_failures,
    }


def prepare_coco(args):
    document = json.loads(args.coco_annotations.read_bytes())
    excluded_ids = read_coco_used_ids(args.coco_used_manifest)
    excluded_sources = related_coco_photos(args.coco_train_annotations)
    excluded_sources.update(sources_for_used_ids(document, excluded_ids))
    return prepare_coco_document(
        args, document, "COCO val", COCO_SOURCE, "coco_images", "coco_holdout",
        args.coco_per_class, excluded_ids, excluded_sources, args.seed,
    )


def prepare_coco_train(args, val_holdout):


    excluded_ids = read_coco_used_ids(args.coco_used_manifest) | set(val_holdout["ids"].tolist())
    document = json.loads(args.coco_train_holdout_annotations.read_bytes())
    val_document = json.loads(args.coco_annotations.read_bytes())
    excluded_sources = sources_for_used_ids(document, excluded_ids)
    excluded_sources.update(sources_for_used_ids(val_document, excluded_ids))
    excluded_sources.update(val_holdout["source_photo_ids"].tolist())
    return prepare_coco_document(
        args, document, "COCO train", COCO_TRAIN_SOURCE, "coco_train_images", "coco_train_holdout",
        args.coco_train_holdout_per_class, excluded_ids, excluded_sources, args.seed + 2,
    )


def evaluate_open_case(image_id, boxes, directory, split):
    path = fetch_image(f"{OPEN_IMAGES}{split}/{image_id}.jpg", directory / f"{image_id}.jpg")
    if path is None:
        return "download_error", None
    try:
        with Image.open(path) as photo:
            ranked = visible_boxes(boxes[image_id], *photo.size)
            if not ranked:
                return "filtered", None
            visible, raw, name = ranked[0]
            side = min(photo.size)
            if visible < max(.80 * raw, .10 * side ** 2):
                return "filtered", None
            if any(other != name and area >= .40 * visible for area, _, other in ranked[1:]):
                return "filtered", None
            pixels = np.asarray(ImageOps.fit(photo.convert("RGB"), (32, 32),
                                             method=Image.Resampling.LANCZOS))
            return "ok", (tuple(photo.size), visible / side ** 2, name, pixels)
    except (OSError, ValueError):
        return "cache_error", None


def prepare_open_images(args):
    boxes = target_boxes(args.oi_classes, args.oi_boxes)
    excluded_ids, excluded_sources = read_open_images_used(args.oi_exclude_open_images)
    coco_sources = related_coco_photos(args.oi_exclude_coco)
    eligible = defaultdict(list)
    stats = defaultdict(int)
    with args.oi_metadata.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            if image_id not in boxes:
                continue
            stats["with_target_boxes"] += 1
            if image_id in excluded_ids:
                stats["excluded_open_images_id"] += 1
                continue
            source = flickr_id(row["OriginalLandingURL"]) or flickr_id(row["OriginalURL"])
            if not source:
                stats["missing_source_photo_id"] += 1
                continue
            if source in excluded_sources or source in coco_sources:
                stats["excluded_source_photo_id"] += 1
                continue
            dominant, _ = max(boxes[image_id],
                              key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]))
            eligible[dominant].append((image_id, source))
    print("Open Images metadata filtering:", dict(stats), flush=True)
    print("Open Images eligible candidates:", {name: len(eligible[name]) for name in FOCUS}, flush=True)

    cache = args.out / f"open_{args.split}_images"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + 1)
    results, photos, seen_sources = [], [], set()
    failures = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for category in FOCUS:
            candidates = [eligible[category][index] for index in rng.permutation(len(eligible[category]))]
            count = 0
            for start in range(0, len(candidates), 32):
                group = candidates[start:start + 32]
                records = pool.map(
                    lambda image_id: evaluate_open_case(image_id, boxes, cache, args.split),
                    [row[0] for row in group],
                )
                for (image_id, source), (status, record) in zip(group, records, strict=True):
                    if status != "ok":
                        failures[status].append(image_id)
                        continue
                    shape, fraction, label, pixels = record
                    if label != category or source in seen_sources:
                        continue
                    seen_sources.add(source)
                    photos.append(pixels)
                    results.append((image_id, source, FOCUS[label], label, *shape, round(fraction, 6)))
                    count += 1
                    if count == args.oi_per_class:
                        break
                if count == args.oi_per_class:
                    break
            print(f"Open Images {category}: {count}/{args.oi_per_class}", flush=True)

    images = np.stack(photos)
    labels = np.asarray([row[2] for row in results], dtype=np.int64)
    ids = np.asarray([row[0] for row in results], dtype=str)
    sources = np.asarray([row[1] for row in results], dtype=str)
    np.savez_compressed(args.out / "open_images_holdout.npz", images=images, labels=labels, ids=ids,
                        source_photo_ids=sources)
    with (args.out / "open_images_holdout_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("open_images_id", "source_photo_id", "label", "class_name", "width", "height",
                         "crop_coverage"))
        writer.writerows(results)

    assert images.shape == (len(results), 32, 32, 3) and images.dtype == np.uint8
    assert len(ids) == len(set(ids.tolist()))
    assert len(sources) == len(set(sources.tolist())) and all(sources)
    assert not set(ids.tolist()) & excluded_ids
    assert not set(sources.tolist()) & excluded_sources
    assert not set(sources.tolist()) & coco_sources
    for status, image_ids in failures.items():
        print(f"Open Images {status}: {len(image_ids)}; first IDs: {image_ids[:10]}", flush=True)
    return {
        "images": images,
        "labels": labels,
        "ids": ids,
        "source_photo_ids": sources,
        "excluded_ids": excluded_ids,
        "excluded_sources": excluded_sources,
        "coco_sources": coco_sources,
        "failures": failures,
    }


def print_counts(title, labels, names, label_map):
    counts = {name: int(np.sum(labels == label_map[name])) for name in names}
    print(f"{title}: {counts}; total={len(labels)}", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--coco-per-class", type=int, default=256)
    parser.add_argument("--coco-train-holdout-per-class", type=int, default=256)
    parser.add_argument("--oi-per-class", type=int, default=128)
    parser.add_argument("--coco-annotations", type=Path, default=DEFAULT_COCO_ANNOTATIONS)
    parser.add_argument("--coco-train-holdout-annotations", type=Path, default=DEFAULT_COCO_TRAIN)
    parser.add_argument("--coco-used-manifest", type=Path, nargs="+", default=DEFAULT_COCO_USED)
    parser.add_argument("--coco-train-annotations", type=Path, nargs="+", default=[DEFAULT_COCO_TRAIN])
    parser.add_argument("--oi-classes", type=Path, default=DEFAULT_OI_CLASSES)
    parser.add_argument("--oi-boxes", type=Path, default=DEFAULT_OI_BOXES)
    parser.add_argument("--oi-metadata", type=Path, default=DEFAULT_OI_METADATA)
    parser.add_argument("--oi-exclude-coco", "--exclude-coco", type=Path, nargs="+",
                        default=[DEFAULT_COCO_TRAIN, DEFAULT_COCO_ANNOTATIONS])
    parser.add_argument("--oi-exclude-open-images", "--exclude-open-images", type=Path, nargs="+",
                        default=DEFAULT_OI_USED)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    coco = prepare_coco(args)
    coco_train = prepare_coco_train(args, coco)
    open_images = prepare_open_images(args)
    coco_counts = print_counts("COCO val holdout", coco["labels"], COCO_CLASSES, LABELS)
    train_counts = print_counts("COCO train holdout", coco_train["labels"], COCO_CLASSES, LABELS)
    print_counts("Open Images holdout", open_images["labels"], tuple(FOCUS), FOCUS)
    assert not set(coco["source_photo_ids"].tolist()) & set(coco_train["source_photo_ids"].tolist())
    assert not set(coco_train["source_photo_ids"].tolist()) & set(open_images["source_photo_ids"].tolist())
    assert not set(coco["source_photo_ids"].tolist()) & set(open_images["source_photo_ids"].tolist())

    print("Exclusion audit: COCO val/train image_id overlap=0; COCO val/train source_photo_id overlap=0; "
          "Open Images ID overlap=0; Open Images source_photo_id overlap=0; "
          "Open Images/COCO source_photo_id overlap=0; all cross-holdout source_photo_id overlap=0", flush=True)
    print(f"COCO val excluded IDs={len(coco['excluded_ids'])}; "
          f"excluded source photos={len(coco['excluded_sources'])}", flush=True)
    print(f"COCO train excluded IDs={len(coco_train['excluded_ids'])}; "
          f"excluded source photos={len(coco_train['excluded_sources'])}", flush=True)
    print(f"Open Images excluded IDs={len(open_images['excluded_ids'])}; "
          f"excluded source photos={len(open_images['excluded_sources'])}; "
          f"excluded COCO source photos={len(open_images['coco_sources'])}", flush=True)
    shortfalls = {name: max(0, args.coco_per_class - coco_counts[name]) for name in COCO_CLASSES}
    if any(shortfalls.values()):
        print(f"COCO val target shortfalls after all mandatory filters: {shortfalls}", flush=True)
    train_shortfalls = {
        name: max(0, args.coco_train_holdout_per_class - train_counts[name]) for name in COCO_CLASSES
    }
    if any(train_shortfalls.values()):
        print(f"COCO train target shortfalls after all mandatory filters: {train_shortfalls}", flush=True)
    minimum = {"car": 256, "cat": 128, "dog": 128, "truck": 128}
    minimum_shortfalls = {name: max(0, minimum[name] - train_counts[name]) for name in COCO_CLASSES}
    if any(minimum_shortfalls.values()):
        print(f"COCO train fallback minimum shortfalls: {minimum_shortfalls}", flush=True)


if __name__ == "__main__":
    main()
