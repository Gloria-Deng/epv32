"""Select VisDrone MOT vehicles from cameras absent from the earlier DET material."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_tracks_20261205"))
from mot_source import fetch, inventory, save_photos, write, RemoteZip, SIZES
sys.path.insert(0, str(BENCH / "image_oblique_vehicle_20261205"))
from prepare_oblique import main_vehicle, normal_box, proximity, valid_target
from prepare_aerial import read


def number(name):
    return int(name.split("_")[0].removeprefix("uav"))


def excluded(archives, earlier):
    used = {number(row["camera"]) for row in read(earlier / "vismot/camera_samples.csv")}
    for path in archives:
        with ZipFile(path) as archive:
            used.update(number(Path(name).stem) for name in archive.namelist()
                        if "/images/" in name and name.lower().endswith(".jpg"))
    return used


def eligible(split, used):
    with ZipFile(RemoteZip(SIZES[split], partial(fetch, split=split))) as archive:
        return {Path(name).stem for name in archive.namelist() if "/annotations/" in name
                and name.endswith(".txt") and number(Path(name).stem) not in used}


def selection(group, frames, size, cap):
    tracks = defaultdict(list)
    for frame, objects in frames.items():
        primary = main_vehicle([(kind, (x, y, w, h), True) for _, kind, x, y, w, h in objects], size)
        truck_available = int(any(row[1] == 9 for row in objects))
        for track, label, x, y, w, h in objects:
            if label not in (1, 9):
                continue
            box = normal_box((x, y, w, h), size)
            if valid_target(box):
                main = primary == (label, box)
                tracks[label, track].append((main, proximity(box), frame, box, truck_available))
    rows = []
    for label in (1, 9):
        choices = sorted(((max(options), track) for (kind, track), options in tracks.items() if kind == label),
                         reverse=True)
        for ((main, _weight, frame, box, available), track) in choices[:cap if label == 1 else 35]:
            rows.append(dict(source="VisDrone MOT fresh", group=group, partition="held", frame=frame,
                             photo=f"{group}_{frame:07}.jpg", track=track,
                             target="primary" if main else "designated", label=label,
                             x=box[0], y=box[1], width=box[2], height=box[3],
                             trucks_visible=available, polygon=""))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--det-archive", nargs="+", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    banned = excluded(args.det_archive, args.previous)
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    selected = []
    for split in ("val", "train"):
        use = eligible(split, banned)
        tracks, entries = inventory(args.out / split / "annotations", split, use)
        preview = [(group, min(n for n in frames if (group, n) in entries)) for group, frames in tracks.items()
                   if any((group, n) in entries for n in frames)]
        paths = save_photos(entries, photos, preview, split)
        for group, n in preview:
            with Image.open(paths[group, n]) as image:
                size = image.size
            rows = selection(group, {n: r for n, r in tracks[group].items() if (group, n) in entries}, size, 26)
            save_photos(entries, photos, sorted({(group, row["frame"]) for row in rows}), split)
            selected.extend(rows)
            print(split, group, "tracked targets", len(rows),
                  "trucks", sum(row["label"] == 9 for row in rows), flush=True)
            banned.add(number(group))
    write(args.out / "photos.csv", selected)


if __name__ == "__main__":
    main()
