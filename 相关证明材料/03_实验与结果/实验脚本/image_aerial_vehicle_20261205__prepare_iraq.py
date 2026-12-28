"""Prepare unaugmented UAV road images grouped by source filename."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_aerial import LOCATOR, ReferenceLocator, decoded_rgb, main_vehicle, make_views, read, write


CLASSES = {"Car": 1, "Taxi": 5, "Truck": 9, "Bus": 7, "Motorcycle": 6}


def frames(archive, truck_targets):
    visited = set()
    for name in sorted(archive.namelist()):
        if not name.endswith(".xml"):
            continue
        path = PurePosixPath(name)
        source = path.name.split("_jpg.rf.", 1)[0]
        prefix, sep, number = source.rpartition("-")
        if not sep or not number.isdecimal() or source in visited:
            continue
        visited.add(source)
        annotation = ElementTree.fromstring(archive.read(name))
        size = tuple(int(annotation.findtext("size/" + axis)) for axis in ("width", "height"))
        vehicles = []
        for entry in annotation.findall("object"):
            x0, y0, x1, y1 = (int(entry.findtext("bndbox/" + axis))
                              for axis in ("xmin", "ymin", "xmax", "ymax"))
            usable = all(entry.findtext(item, "0") == "0" for item in ("truncated", "difficult", "occluded"))
            vehicles.append((CLASSES[entry.findtext("name")], (x0, y0, x1 - x0, y1 - y0), usable))
        target = main_vehicle(vehicles, size, truck_crop=truck_targets)
        if target is not None:
            label, box = target
            yield str(path.with_suffix(".jpg")), prefix, int(number), label, box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truck-targets", action="store_true")
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    photo_dir = args.out / "photos"
    photo_dir.mkdir(exist_ok=True)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True,
                               threads=5, allow_spinning=False)
    rng = np.random.default_rng(125008)
    choice = read(args.policy)[0]
    events, images = [], defaultdict(list)
    excluded = {row["photo"] for row in read(args.exclude)} if args.exclude else set()
    with ZipFile(args.archive) as archive:
        rows = list(frames(archive, args.truck_targets))
        recent = defaultdict(list)
        counts = Counter()
        per_class = Counter()
        for index in rng.permutation(len(rows)):
            path, group, number, label, box = rows[index]
            if PurePosixPath(path).name in excluded:
                continue
            if per_class[label] >= 100 or counts[group, label] >= 18:
                continue
            if any(abs(number - previous) < 12 for previous in recent[group]):
                continue
            data = archive.read(path)
            with Image.open(BytesIO(data)) as stored:
                photo = decoded_rgb(stored)
                views, stats = make_views(photo, box, locator, choice, rng)
            local = photo_dir / PurePosixPath(path).name
            local.write_bytes(data)
            source = "Iraq UAV truck crops" if args.truck_targets else "Iraq UAV"
            events.append(dict(source=source, group=group, frame=number, photo=local.name,
                               local_photo=str(local), label=label, camera="aerial",
                               annotated_area=box[2] * box[3], **stats))
            for mode, view in views.items():
                images[mode].append(view)
            recent[group].append(number)
            counts[group, label] += 1
            per_class[label] += 1
        print("Iraq UAV tested photos", dict(per_class), "groups", len(recent), flush=True)
    write(args.out / "photos.csv", events)
    np.savez_compressed(args.out / "inputs.npz", labels=[row["label"] for row in events],
                        **{name: np.stack(views) for name, views in images.items()})


if __name__ == "__main__":
    main()
