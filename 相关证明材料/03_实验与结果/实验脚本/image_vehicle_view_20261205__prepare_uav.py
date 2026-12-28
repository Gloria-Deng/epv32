"""Prepare classified photos and an aligned vehicle view from UAV-OBB annotations."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_vod import LOCATOR, ReferenceLocator, decoded_rgb, frame, views, write
from vehicle_locator import ORDINARY, blend_context


TARGETS = {2: 1, 5: 9}


def dominant(entries, width, height, marked_category=None):
    side = min(width, height)
    left, top = (width - side) / 2, (height - side) / 2
    choices = []
    for category, polygon in entries:
        points = polygon * (width, height)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        overlap = max(0., min(left+side, x1)-max(left, x0)) * max(0., min(top+side, y1)-max(top, y0))
        area = (x1 - x0) * (y1 - y0)
        choices.append((overlap, category, area, (x0, y0, x1, y1), points))
    if marked_category is not None:
        choices = [item for item in choices if item[1] == marked_category]
    if not choices:
        return None
    choices.sort(key=lambda item: item[0], reverse=True)
    overlap, category, area, box, points = choices[0]
    minimum_area = .0005 if marked_category is not None else .0035
    if category not in TARGETS or overlap < max(minimum_area * side * side, .80 * area):
        return None
    if any(other != category and visible > .55 * overlap for visible, other, *_ in choices[1:]):
        return None
    return TARGETS[category], box, points, overlap / (side * side)


def aligned_vehicle(photo, corners):
    """Rotate the original box's long axis to horizontal using equal sampling on both axes."""
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    axis = edges[lengths.argmax()] / lengths.max()
    if axis[0] < 0:
        axis = -axis
    orthogonal = np.array((-axis[1], axis[0]))
    step = lengths.max() * 1.40 / 28
    short_pixels = int(np.clip(2 * round(14 * lengths.min() / lengths.max()), 12, 28))
    begin = corners.mean(axis=0) - step * (14 * axis + short_pixels / 2 * orthogonal)
    x, y = axis * step
    wx, wy = orthogonal * step
    patch = photo.transform((28, short_pixels), Image.Transform.AFFINE,
                            (x, wx, begin[0], y, wy, begin[1]),
                            Image.Resampling.BICUBIC)
    return blend_context(frame(photo, ORDINARY), np.asarray(patch))


def photo_key(name):
    stem = PurePosixPath(name).name.split("_jpg.", 1)[0]
    if "_frame_" in stem:
        video, number = stem.rsplit("_frame_", 1)
    else:
        video, number = "", stem.removeprefix("frame_")
    return stem, video or "unprefixed", int(number) if number.isdecimal() else None


def rows(archive):
    for name in sorted(n for n in archive.namelist() if "/labels/" in n and n.endswith(".txt")):
        values = []
        for row in archive.read(name).decode("ascii").splitlines():
            category, *coordinates = row.split()
            values.append((int(category), np.array(coordinates, dtype=float).reshape(4, 2)))
        if values:
            yield name.replace("/labels/", "/images/").removesuffix(".txt") + ".jpg", values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-video", type=int, default=24)
    parser.add_argument("--marked-targets", action="store_true")
    args = parser.parse_args()
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    records, images = [], defaultdict(list)
    used = set()
    spacing = defaultdict(list)
    counts = Counter()
    generator = np.random.default_rng(20261312)
    with ZipFile(args.archive) as archive:
        collection = list(rows(archive))
        indices = generator.permutation(len(collection))
        for category, n in ((category, n) for category in ((5, 2) if args.marked_targets else (None,))
                            for n in indices):
            name, boxes = collection[n]
            if category is not None and all(box_class != category for box_class, _ in boxes):
                continue
            key, video, number = photo_key(name)
            if key in used:
                continue
            if number is not None and any(abs(number-i) < 4 for i in spacing[video]):
                continue
            raw = archive.read(name)
            with Image.open(BytesIO(raw)) as source:
                target = dominant(boxes, *source.size, marked_category=category)
                if target is None:
                    continue
                label, box, corners, area = target
                if counts[video, label] >= args.per_video:
                    continue
                photo = decoded_rgb(source)
                choices = views(photo, box, locator)
                choices["aligned"] = aligned_vehicle(photo, corners)
            for mode, image in choices.items():
                images[mode].append(image)
            path = photos / PurePosixPath(name).name
            path.write_bytes(raw)
            counts[video, label] += 1
            used.add(key)
            if number is not None:
                spacing[video].append(number)
            records.append(dict(photo=path.name, local_photo=path.as_posix(), group=video,
                                label=label, area=area, target_source="marked" if args.marked_targets else "main"))
            if len(records) % 80 == 0:
                print("UAV-OBB photos", len(records), flush=True)
    print("UAV-OBB video and class", dict(counts), flush=True)
    write(args.out / "evaluation.csv", records)
    np.savez_compressed(args.out / "evaluation.npz", labels=[row["label"] for row in records],
                        **{name: np.stack(data) for name, data in images.items()})


if __name__ == "__main__":
    main()
