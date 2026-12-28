"""Select spaced labelled RGB photographs from the authors' TrafficNight archive."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import requests


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_object_background_20261205"),
               str(BENCH / "image_oblique_vehicle_20261205")]
from prepare_songdo import RemoteZip, jpeg_entry
from prepare_oblique import main_vehicle, normal_box, valid_target, write


URL = ("https://drive.usercontent.google.com/download?"
       "id=1CfLUlaJ9N2HdfEi3qEZ8Sfa0aUJw9rR9&export=download&confirm=t")
SIZE = 1480788491
CLASSES = {"Car": 1, "Trucks": 9, "Buses": 7, "Tractor": 6, "Semi-Trailers": 5, "Empty Semi-Trailers": 5}
PARTITIONS = {
    "20231026": "train",
    "20231027": "development",
    "20231028": "held",
    "20231029": "train",
    "20231031": "held",
    "20231101": "development",
    "20231102": "held",
}


def fetch(first, length):
    last = min(SIZE, first + length) - 1
    for attempt in range(4):
        try:
            headers = {"Range": f"bytes={first}-{last}"}
            with requests.get(f"{URL}&segment={first}-{last}", headers=headers,
                              timeout=28, stream=True) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {first}-{last}/{SIZE}":
                    raise OSError("TrafficNight did not return the requested archive bytes")
                return response.content
        except OSError:
            if attempt == 3:
                raise


def members():
    with ZipFile(RemoteZip(SIZE, fetch)) as archive:
        photos = sorted((e for e in archive.infolist() if e.filename.lower().endswith(".jpg")),
                        key=lambda entry: entry.filename)
        return [(photo, archive.getinfo(photo.filename[:-4] + ".json")) for photo in photos]


def spaced(entries, seconds):
    grouped = defaultdict(list)
    for photo, note in entries:
        stamp = Path(photo.filename).stem.split("_")[1]
        moment = datetime.strptime(stamp, "%Y%m%d%H%M%S")
        group = grouped[stamp[:8]]
        if not group or (moment - group[-1][0]).total_seconds() >= seconds:
            group.append((moment, photo, note))
    return [(photo, note) for group in grouped.values() for _, photo, note in group]


def photo_and_note(folder, pair):
    photo, note = pair
    image_path = folder / Path(photo.filename).name
    mark_path = folder / Path(note.filename).name
    if not image_path.exists() or not mark_path.exists():
        first = min(photo.header_offset, note.header_offset)
        last = max(e.header_offset + e.compress_size + 512 for e in pair)
        data = fetch(first, last - first)

        def extract(offset, length):
            return data[offset - first:offset - first + length]

        image_path.write_bytes(jpeg_entry(photo, extract))
        mark_path.write_bytes(jpeg_entry(note, extract))
    return image_path, mark_path


def targets(path):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    size = (document["imageWidth"], document["imageHeight"])
    objects = []
    for shape in document["shapes"]:
        kind = CLASSES[shape["label"]]
        points = np.asarray(shape["points"])
        low = points.min(axis=0)
        high = points.max(axis=0)
        inside = bool((low >= 0).all() and (high <= size).all())
        objects.append((kind, (*map(int, low), *map(int, high - low)), inside))
    primary = main_vehicle(objects, size)
    main_label = None
    if primary and valid_target(primary[1]):
        main_label = primary[0]
        yield "primary", *primary
    for kind in (1, 9):
        if kind == main_label:
            continue
        alternatives = []
        for label, bounds, inside in objects:
            rect = normal_box(bounds, size)
            if label == kind and inside and valid_target(rect):
                x, y, w, h = rect
                radius = (x + w / 2 - .5) ** 2 + (y + h / 2 - .5) ** 2
                alternatives.append((radius, rect))
        if alternatives:
            yield "designated", kind, min(alternatives)[1]


def prepare(folder, seconds):
    raw = folder / "photos"
    raw.mkdir(parents=True, exist_ok=True)
    entries = spaced(members(), seconds)
    print(f"TrafficNight archive: {len(entries)} planned photographs", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for pos, (photo, mark) in enumerate(pool.map(partial(photo_and_note, raw), entries), 1):
            stamp = photo.stem.split("_")[1]
            group = stamp[:8]
            for target, label, box in targets(mark):
                records.append(dict(source="TrafficNight", group=group, partition=PARTITIONS[group],
                                    frame=stamp, photo=photo.name, track="", target=target, label=label,
                                    x=box[0], y=box[1], width=box[2], height=box[3]))
            if pos % 35 == 0 or pos == len(entries):
                print("TrafficNight originals", pos, "/", len(entries), flush=True)
    write(folder / "photos.csv", records)
    print("TrafficNight annotated instances", len(records), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--seconds", type=int, default=24)
    args = parser.parse_args()
    prepare(args.work, args.seconds)
