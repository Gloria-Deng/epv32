"""Prepare three-frame vehicle clips and compare class-neutral framing."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from mot_source import inventory, save_photos


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_vehicle_20261205"))
from prepare_oblique import (LOCATOR, ReferenceLocator, aerial_detail, annotations, decoded_rgb,
                             geometries, index, main_vehicle, normal_box, original_photo, proximity,
                             valid_target)
from prepare_aerial import read, write


SIDE = ("uav0000120_04775_v", "uav0000355_00001_v", "uav0000370_00001_v")
OTHER = ("uav0000077_00720_v", "uav0000188_00000_v", "uav0000249_00001_v")
WINDOW = (.12, .12, .88, .88)
INNER_WINDOW = (.24, .24, .76, .76)
GAP = 4
ABSENT = (.5, .5, 1., 1., 0.)


def uavdt_inputs(source, previous, work):
    rows = read(previous / "photos.csv")
    groups = {row["group"] for row in rows}
    catalog = index(source / "uavdt_official_catalog.bin")
    annotations_path = source / "uavdt-annotations.zip"
    if not annotations_path.is_file():
        annotations_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip"
    with ZipFile(annotations_path) as archive:
        clips = annotations(archive, groups)
    work.mkdir(parents=True, exist_ok=True)

    def collect(row):
        group, frame, track = row["group"], int(row["frame"]), int(row["track"])
        numbers = (frame - GAP, frame, frame + GAP)
        if any((group, number) not in catalog for number in numbers):
            return None
        mark = next((box for _, box, visible, i in clips[group][frame] if i == track and visible), None)
        if mark is None:
            return None
        paths = []
        for number in numbers:
            path = previous / "photos" / f"{group}_{number:06}.jpg"
            if not path.is_file():
                path = work / path.name
                if not path.exists():
                    path.write_bytes(original_photo(catalog[group, number]))
            paths.append(path)
        with Image.open(paths[1]) as photo:
            box = normal_box(mark, photo.size)
        return dict(group=group, angle="side", track=track, frame=frame, box=box,
                    target="primary" if row["source"].endswith("main") else "designated",
                    label=int(row["label"]), images=tuple(paths))

    with ThreadPoolExecutor(max_workers=12) as executor:
        return [row for row in executor.map(collect, rows) if row is not None]


def choose_mot(records, entries, dimensions):
    chosen = []
    for group in (*SIDE, *OTHER):
        frames = records[group]
        size = dimensions[group]
        options = defaultdict(list)
        for frame, objects in frames.items():
            if any((group, frame + offset) not in entries for offset in (-GAP, 0, GAP)):
                continue
            adjacent = [{r[0] for r in frames.get(frame + delta, ())} for delta in (-GAP, GAP)]
            primary = main_vehicle([(kind, (x, y, w, h), True) for _, kind, x, y, w, h in objects], size)
            for track, label, x, y, w, h in objects:
                if label not in (1, 9) or any(track not in neighbors for neighbors in adjacent):
                    continue
                box = normal_box((x, y, w, h), size)
                if not valid_target(box):
                    continue
                main = primary == (label, box)
                options[label, track].append((main, proximity(box), frame, box))
        ranked = {label: sorted(((main, score, frame, track, box)
                                 for (category, track), values in options.items() if category == label
                                 for main, score, frame, box in [max(values)]), reverse=True)
                  for label in (9, 1)}
        for label, candidates in ranked.items():
            for main, _, frame, track, box in candidates[:18]:
                chosen.append(dict(group=group, angle="side" if group in SIDE else "oblique",
                                   track=track, frame=frame, box=box,
                                   target="primary" if main else "designated", label=label))
    return chosen


def mot_inputs(work):
    dimensions = {row["camera"]: (int(row["width"]), int(row["height"]))
                  for row in read(work / "camera_samples.csv")}
    records, entries = inventory(work / "annotations")
    clips = choose_mot(records, entries, dimensions)
    keys = sorted({(row["group"], row["frame"] + delta) for row in clips for delta in (-GAP, 0, GAP)})
    paths = save_photos(entries, work / "photos", keys)
    for row in clips:
        row["images"] = tuple(paths[row["group"], row["frame"] + delta] for delta in (-GAP, 0, GAP))
    return clips


def alignment(left, right):
    """Compare box centres in units of vehicle size and penalize a change of shape."""
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)))
    a, b = left[:, None, :], right[None, :, :]
    scale = (a[..., 2:] + b[..., 2:]) / 2
    travel = np.square((a[..., :2] - b[..., :2]) / np.maximum(scale, .012)).sum(axis=-1)
    shape = np.square(np.log(np.maximum(a[..., 2:], .005) / np.maximum(b[..., 2:], .005))).sum(axis=-1)
    return np.exp(-1.35 * travel - shape)


def priority(boxes, scores):
    distance = np.square(boxes[:, :2] - .5).sum(axis=1)
    return scores * (.05 + np.sqrt(boxes[:, 2:].prod(axis=1))) * np.exp(-18 * distance)


def pick(boxes, scores, ranks):
    if not len(scores):
        return ABSENT
    best = int(np.argmax(ranks))
    return (*map(float, boxes[best]), float(scores[best]))


def sustained(before, middle, after, strength, interpolate):
    boxes, scores = middle
    neighbors = alignment(boxes, before[0]) * before[1]
    following = alignment(boxes, after[0]) * after[1]
    support = np.sqrt(neighbors.max(axis=1, initial=0) * following.max(axis=1, initial=0))
    ranks = priority(boxes, scores) * (1 + strength * support)
    if interpolate and len(before[1]) and len(after[1]):
        match = alignment(before[0], after[0])
        joint = match * np.sqrt(before[1][:, None] * after[1])
        left, right = np.where(joint >= .24)
        inferred = (before[0][left] + after[0][right]) / 2
        certainty = joint[left, right] * .8
        # Keep measured boxes when the middle frame already contains that vehicle.
        novel = alignment(inferred, boxes).max(axis=1, initial=0) < .54
        inferred, certainty = inferred[novel], certainty[novel]
        ranks = np.r_[ranks, priority(inferred, certainty)]
        boxes = np.concatenate((boxes, inferred))
        scores = np.r_[scores, certainty]
    return pick(boxes, scores, ranks)


def refine_small_vehicle(detector, photo, current):
    x, y, width, height, confidence = current
    if confidence >= .20 and min(width, height) >= .055 and np.hypot(x - .5, y - .5) <= .13:
        return current
    boxes, scores = detector.vehicle_boxes(photo, INNER_WINDOW)
    if not len(scores):
        return current
    candidates = np.vstack((current[:4], boxes))
    ratings = np.r_[confidence, scores]
    ranks = priority(candidates, ratings)
    # Boxes at the inner crop's boundary can be cut off by the locator input.
    corners = np.c_[boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2]
    complete = np.all(corners[:, :2] > .245, axis=1) & np.all(corners[:, 2:] < .755, axis=1)
    ranks[1:] *= complete & (scores >= .20)
    if not np.any(ranks[1:] > ranks[0]):
        return current
    return pick(candidates, ratings, ranks)


def render(rows, detector, settings):
    pictures, meta = defaultdict(list), defaultdict(list)
    for pos, row in enumerate(rows):
        images = []
        for path in row["images"]:
            with Image.open(path) as original:
                rgb = decoded_rgb(original)
                rgb.load()
                images.append(rgb)
        before, photo, after = images
        started = perf_counter()
        boxes, scores = detector.vehicle_boxes(photo, WINDOW)
        current = pick(boxes, scores, priority(boxes, scores))
        single_ms = (perf_counter() - started) * 1000
        start_motion = perf_counter()
        flank = [detector.vehicle_boxes(image, WINDOW) for image in (before, after)]
        neighbor_ms = (perf_counter() - start_motion) * 1000
        x, y, w, h = row["box"]
        variants = {"published": (current, single_ms),
                    "marked": ((x + w / 2, y + h / 2, w, h, 1.), 0.)}
        start_zoom = perf_counter()
        zoomed = refine_small_vehicle(detector, photo, current)
        variants["inner"] = (zoomed, single_ms + (perf_counter() - start_zoom) * 1000)
        for name, (strength, interpolate) in settings.items():
            started = perf_counter()
            box = sustained(flank[0], (boxes, scores), flank[1], strength, interpolate)
            variants[name] = (box, single_ms + neighbor_ms + (perf_counter() - started) * 1000)
        for mode, (box, elapsed) in variants.items():
            start_crop = perf_counter()
            pixels = aerial_detail(photo, box, .20)
            elapsed += (perf_counter() - start_crop) * 1000
            coverage, hits = geometries(row["box"], box, .20)
            info = {key: row[key] for key in ("group", "angle", "track", "frame", "target", "label")}
            meta[mode].append(dict(**info, photo=row["images"][1].name, mode=mode, center=hits,
                                   coverage=round(coverage, 4), host_ms=round(elapsed, 3)))
            pictures[mode].append(pixels)
        if (pos + 1) % 30 == 0:
            print("Clips prepared", pos + 1, "/", len(rows), flush=True)
    return pictures, meta


def output(folder, images, rows):
    folder.mkdir(parents=True, exist_ok=True)
    order = [item for mode in images for item in rows[mode]]
    write(folder / "order.csv", order)
    np.savez_compressed(folder / "inputs.npz", images=np.concatenate([images[key] for key in images]),
                        labels=[row["label"] for row in order])


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("uavdt", "dev", "mot", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    development = uavdt_inputs(args.uavdt, args.dev, args.out / "uavdt_neighbors")
    settings = {"agree": (1.4, False), "recover": (1.4, True), "strong": (3.0, True)}
    images, rows = render(development, detector, settings)
    output(args.out / "dev", images, rows)
    metrics = [dict(mode=key, samples=len(values), hits=sum(row["center"] for row in values),
                    primary_hits=sum(row["center"] for row in values if row["target"] == "primary"),
                    truck_hits=sum(row["center"] for row in values if row["label"] == 9),
                    median_host_ms=round(float(np.median([row["host_ms"] for row in values])), 3))
               for key, values in rows.items()]
    write(args.out / "development.csv", metrics)
    chosen = max((row for row in metrics if row["mode"] in settings),
                 key=lambda row: (row["truck_hits"], row["primary_hits"], row["hits"], -row["median_host_ms"]))
    print("Development", metrics, "chosen", chosen["mode"], flush=True)
    held = mot_inputs(args.mot)
    results, order = render(held, detector, {chosen["mode"]: settings[chosen["mode"]]})
    output(args.out / "visdrone", results, order)
    print("VisDrone clips", len(held), flush=True)


if __name__ == "__main__":
    main()
