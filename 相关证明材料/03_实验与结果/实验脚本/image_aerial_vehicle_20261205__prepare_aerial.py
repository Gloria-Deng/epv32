"""Prepare centre-labelled aerial scenes and matched original-resolution crops."""

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image


LOCATOR = Path(__file__).resolve().parents[1] / "image_vehicle_locator_20261205"
sys.path.insert(0, str(LOCATOR))
from aerial_crop import aerial_detail, centered_box
from reference_locator import ReferenceLocator
from subject_detail import detail
from vehicle_locator import ORDINARY, coverage, decoded_rgb


VIEWS = {"central": 1., "zoom76": .76, "zoom60": .60}
CONFIDENCES = (.20, .30, .45)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_vehicle(items, size, truck_crop=False):
    width, height = size
    span = min(size)
    left, top = (width - span) / 2, (height - span) / 2
    positions = []
    for label, bounds, usable in items:
        if truck_crop and label != 9:
            continue
        x, y, w, h = bounds
        x, y = (x - left) / span, (y - top) / span
        w, h = w / span, h / span
        offset = (x + w / 2 - .5) ** 2 + (y + h / 2 - .5) ** 2
        radius = .48 if truck_crop else .24
        if offset > radius ** 2 or min(w, h) < .008:
            continue
        keeps = coverage((x, y, w, h), ORDINARY)
        if keeps < .85:
            continue
        priority = (w * h) ** .30 * np.exp(-21. * offset)
        positions.append((priority, label, (x, y, w, h), usable, offset))
    positions.sort(reverse=True)
    if not positions:
        return None
    score, label, bounds, usable, offset = positions[0]
    if label not in (1, 9) or not usable:
        return None
    if any(other != label and strength > .76 * score for strength, other, *_ in positions[1:]):
        return None
    return label, bounds


def visdrone_sources(archive):
    mapping = {4: 1, 5: 5, 6: 9, 9: 7}
    for path in sorted(archive.namelist()):
        if "/annotations/" not in path or not path.endswith(".txt"):
            continue
        camera, ti, *_ = PurePosixPath(path).stem.split("_")
        image = path.replace("/annotations/", "/images/").removesuffix(".txt") + ".jpg"
        objects = []
        for entry in archive.read(path).decode("ascii").splitlines():
            x, y, w, h, active, label, trunc, occult = map(int, entry.split(",")[:8])
            if active and label in mapping:
                objects.append((mapping[label], (x, y, w, h), trunc == 0 and occult < 2))
        if objects:
            yield image, camera, int(ti), objects


def geometries(result, box, threshold):
    x, y, w, h, confidence = box
    if confidence < threshold or min(w, h) <= 0:
        return 0., 0
    bounds = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    true_x, true_y, true_w, true_h = result
    hits = true_x <= x <= true_x + true_w and true_y <= y <= true_y + true_h
    return coverage(result, bounds), int(hits)


def make_views(photo, shape, detector, choice, rng):
    x, y, width, height = shape
    center = (x + width / 2, y + height / 2, width, height, 1.)
    images = {"marked": aerial_detail(photo, center, .45)}
    info = {}
    if detector is None:
        jitter = np.array(center)
        jitter[:2] += rng.uniform(-.11, .11, 2) * (width, height)
        jitter[2:4] *= rng.uniform(.92, 1.20, 2)
        images["jitter"] = aerial_detail(photo, jitter, .45)
    else:
        original_box = detector.locate_box(photo)
        images["current"] = detail(photo, original_box)
        info["current_coverage"], info["current_center_correct"] = geometries(shape, original_box, .45)
        settings = [(choice["scale"], float(choice["threshold"]), "selected")] if choice else [
            (key, threshold, f"{key}_{int(100*threshold)}") for key in VIEWS for threshold in CONFIDENCES
        ]
        boxes = {key: centered_box(detector, photo, VIEWS[key]) for key in dict.fromkeys(row[0] for row in settings)}
        for scale, threshold, mode in settings:
            guess = boxes[scale]
            images[mode] = aerial_detail(photo, guess, threshold)
            info[f"{mode}_coverage"], info[f"{mode}_center_correct"] = geometries(shape, guess, threshold)
    return images, info


def collect(archive, records, args, rng):
    limit = args.per_class
    order = rng.permutation(len(records))
    counts = Counter()
    totals = Counter()
    history = defaultdict(list)
    selected = []
    passes = (False, True) if args.partition == "training" else (False,)
    for trucks_only, i in ((focus, i) for focus in passes for i in order):
        if trucks_only and totals[9] >= limit:
            break
        member, group, index, objects = records[i]
        if trucks_only and all(row[0] != 9 for row in objects):
            continue
        if any(abs(index - previous) < args.frame_gap for previous in history[group]):
            continue
        img = archive.open(member)
        with img, Image.open(img) as source:
            match = main_vehicle(objects, source.size, truck_crop=trucks_only)
            if match is None:
                continue
            label, bounds = match
        if counts[group, label] >= args.per_video or totals[label] >= limit:
            continue
        selected.append((member, group, index, label, bounds))
        history[group].append(index)
        counts[group, label] += 1
        totals[label] += 1
        if len(selected) == limit * 2:
            break
    return selected


def prepare(archive, records, args):
    rng = np.random.default_rng(20261415)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = read(args.chosen)[0] if args.chosen else None
    if args.partition == "training":
        detector = None
    else:
        detector = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5,
                                    allow_spinning=False)
    manifests, stack = [], defaultdict(list)
    selected = collect(archive, records, args, rng)
    print(args.partition, "scenes", len({row[1] for row in selected}), "photos",
          dict(Counter(row[3] for row in selected)), flush=True)
    for i, (member, group, index, label, bounds) in enumerate(selected, start=1):
        content = archive.read(member)
        with Image.open(BytesIO(content)) as stored:
            photo = decoded_rgb(stored)
            views, stats = make_views(photo, bounds, detector, chosen, rng)
        for name, pixels in views.items():
            stack[name].append(pixels)
        tag = PurePosixPath(member).name
        path = ""
        if args.partition == "evaluation":
            folder = args.out / "photos"
            folder.mkdir(exist_ok=True)
            path = folder / f"{group}_{tag}"
            path.write_bytes(content)
        manifests.append(dict(source=args.source, group=group, frame=index, photo=tag, label=label,
                              local_photo=str(path), annotated_area=bounds[2] * bounds[3], **stats))
        if i % 160 == 0 or i == len(selected):
            print(args.partition, i, len(selected), flush=True)
    write(args.out / "photos.csv", manifests)
    np.savez_compressed(args.out / "inputs.npz", labels=[row["label"] for row in manifests],
                        **{name: np.stack(images) for name, images in stack.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", choices=("training", "development", "evaluation"), required=True)
    parser.add_argument("--chosen", type=Path)
    parser.add_argument("--per-class", type=int, default=480)
    parser.add_argument("--per-video", type=int, default=30)
    parser.add_argument("--frame-gap", type=int, default=24)
    parser.add_argument("--source", choices=("VisDrone",), default="VisDrone")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        records = list(visdrone_sources(archive))
        groups = sorted({row[1] for row in records})
        if args.partition != "evaluation":
            rng = np.random.default_rng(64129)
            chosen = {groups[i] for i in rng.permutation(len(groups))[:len(groups) // 4]}
            records = [row for row in records if (row[1] in chosen) == (args.partition == "development")]
        prepare(archive, records, args)


if __name__ == "__main__":
    main()
