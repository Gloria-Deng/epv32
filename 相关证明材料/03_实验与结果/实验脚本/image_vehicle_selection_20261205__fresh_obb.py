"""Select independently captured urban road images with oriented annotations."""

from argparse import ArgumentParser
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_vehicle_20261205"))
from prepare_oblique import main_vehicle, normal_box, proximity, valid_target, write


FRAME = re.compile(r"^(?:(.+)_)?frame_(\d+)_")
KINDS = {0: 6, 1: 7, 2: 1, 3: 5, 4: 5, 5: 9}


def candidates(archive):
    groups = defaultdict(list)
    used = set()
    for entry in archive.namelist():
        if not any(part in entry for part in ("/valid/images/", "/test/images/")) or not entry.lower().endswith(".jpg"):
            continue
        photo = PurePosixPath(entry)
        match = FRAME.match(photo.name)
        if match is None:
            continue
        annotation = entry.replace("/images/", "/labels/")[:-4] + ".txt"
        region, frame = match.group(1) or "frame", int(match.group(2))
        if (region, frame) in used:
            continue
        used.add((region, frame))
        rows = [line.split() for line in archive.read(annotation).decode("utf-8-sig").splitlines() if line.strip()]
        if rows:
            groups[region].append((frame, entry, rows))
    return groups


def per_image(tags, size):
    objects = []
    polygons = {}
    side = min(size)
    shift = (np.array(size) - side) / 2
    for parts in tags:
        label = KINDS[int(parts[0])]
        corners = np.asarray(parts[1:], dtype=float).reshape(4, 2) * size
        low, high = corners.min(axis=0), corners.max(axis=0)
        extent = (*low, *(high - low))
        visible = bool(np.all(low >= 0) and np.all(high <= size))
        objects.append((label, extent, visible))
        polygons[label, extent] = (corners - shift) / side
    primary = main_vehicle(objects, size)
    options = defaultdict(list)
    for label, extent, good in objects:
        if not good or label not in (1, 9):
            continue
        box = normal_box(extent, size)
        if valid_target(box):
            options[label].append((primary == (label, box), proximity(box), box, polygons[label, extent]))
    return {kind: max(items, key=lambda item: item[:2]) for kind, items in options.items()}


def subset(group, frames, archive, photos):
    ranked = defaultdict(list)
    for frame, member, annotations in frames:
        body = archive.read(member)
        with Image.open(BytesIO(body)) as image:
            size = image.size
        for label, (main, weight, box, corners) in per_image(annotations, size).items():
            any_truck = int(any(int(row[0]) == 5 for row in annotations))
            ranked[label].append((main, weight, frame, box, corners, member, any_truck))
    records = []
    for label, ranked_rows in ranked.items():
        used = []
        for main, _, frame, box, corners, member, available in sorted(ranked_rows,
                                                                       key=lambda item: item[:3], reverse=True):
            if any(abs(frame - earlier) < 8 for earlier in used):
                continue
            used.append(frame)
            path = photos / PurePosixPath(member).name
            if not path.exists():
                path.write_bytes(archive.read(member))
            records.append(dict(source="UAV-OBB fresh", group=group, partition="held", frame=frame,
                                photo=path.name, track="", target="primary" if main else "designated",
                                label=label, x=box[0], y=box[1], width=box[2], height=box[3],
                                trucks_visible=available, polygon=" ".join(f"{v:.9f}" for v in corners.ravel())))
            if len(used) == 12:
                break
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        groups = candidates(archive)
        all_rows = []
        for group, frames in sorted(groups.items()):
            if len(frames) < 2:
                continue
            rows = subset(group, frames, archive, photos)
            if rows:
                all_rows.extend(rows)
                print(group, len(frames), len(rows), sum(row["label"] == 9 for row in rows), flush=True)
    write(args.out / "photos.csv", all_rows)
    print("UAV-OBB labelled targets", len(all_rows), flush=True)


if __name__ == "__main__":
    main()
