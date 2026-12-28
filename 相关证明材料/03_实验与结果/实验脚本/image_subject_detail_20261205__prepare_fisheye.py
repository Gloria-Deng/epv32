"""Read photographs from FishEye8K cameras unused by previous project evaluations."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys


ROAD = Path(__file__).resolve().parents[1] / "image_road_views_20261205"
sys.path.insert(0, str(ROAD))
from prepare_road_views import candidates, dominant, remote_photo
from prepare_road_views import Frame


def choose(metadata, earlier, per_camera):
    with earlier.open(encoding="utf8", newline="") as stream:
        used = {row["camera"] for row in csv.DictReader(stream) if row["source"] == "FishEye8K"}
    with metadata.open(encoding="utf8") as stream:
        samples = json.load(stream)["samples"]
    selected = []
    for row in samples:
        camera, period, index = Path(row["filepath"]).stem.split("_")
        if camera in used or "train" not in row["tags"]:
            continue
        width, height = (row["metadata"][key] for key in ("width", "height"))
        objects = []
        for vehicle in row["detections"]["detections"]:
            if vehicle["label"] in ("Car", "Truck", "Bus", "Bike"):
                x, y, w, h = vehicle["bounding_box"]
                objects.append((vehicle["label"], (x * width, y * height, w * width, h * height),
                                not vehicle["iscrowd"]))
        match = dominant(objects, width, height)
        if match:
            selected.append(Frame(row["filepath"], camera, f"{camera}_{period}", int(index),
                                  width, height, *match))
    return candidates(selected, per_camera)


def fetch(sample, root):
    photo = root / Path(sample.filename).name
    if not photo.exists():
        photo.write_bytes(remote_photo(sample.filename))
    x, y, width, height = sample.box
    return dict(photo=photo.name, local_photo=photo.as_posix(), group=sample.camera,
                label=sample.label, sequence=sample.segment, frame=sample.frame, area=sample.coverage,
                x0=x, y0=y, x1=x + width, y1=y + height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, default=ROAD / "photos.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-camera", type=int, default=18)
    args = parser.parse_args()
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    selected = choose(args.metadata, args.earlier, args.per_camera)
    print(dict(Counter((item.camera, item.label) for item in selected)), flush=True)
    manifest = []
    with ThreadPoolExecutor(max_workers=10) as workers:
        for i, row in enumerate(workers.map(lambda sample: fetch(sample, photos), selected), start=1):
            manifest.append(row)
            if i % 40 == 0 or i == len(selected):
                print("FishEye8K", i, len(selected), flush=True)
    with (args.out / "new_cameras.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
