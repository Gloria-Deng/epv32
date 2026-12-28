#!/usr/bin/env python3
"""Rebuild 58 BDD100K val candidates from cached revised boxes and legacy attributes."""
import csv
import hashlib
import json
import urllib.request
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from prepare_bdd_candidates import IMAGE_ZIP, RemoteReader

HERE = Path(__file__).resolve().parent
WORK = Path("E:/codexproject/night_independent_20261207")
PHOTOS = WORK / "bdd_images"
CACHE = WORK / "bdd100k_val_mirror.csv"
LEGACY = WORK / "bdd100k_labels.zip"
OUT = HERE / "bdd_candidates_58.csv"
# The original audit counted broad road candidates. Two-wheelers are retained here
# as candidates and must be decided by visual review, not by absent box labels.
CANDIDATE_BOX_LABELS = {"bus", "car", "train", "truck"}
VEHICLE_LABELS = CANDIDATE_BOX_LABELS | {"motorcycle", "bicycle", "other vehicle", "trailer"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    PHOTOS.mkdir(parents=True, exist_ok=True)
    box_labels = {}
    source_vehicle_count = {}
    for row in read_csv(CACHE):
        photo = Path(row["image_path"]).name
        box_labels.setdefault(photo, set()).add(row["class_name"])
        source_vehicle_count[photo] = source_vehicle_count.get(photo, 0) + int(row["class_name"] in VEHICLE_LABELS)
    candidates = []
    with ZipFile(LEGACY) as archive:
        for name in sorted(n for n in archive.namelist() if n.startswith("100k/val/") and n.endswith(".json")):
            info = json.loads(archive.read(name))
            attributes = info["attributes"]
            photo = Path(name).with_suffix(".jpg").name
            if attributes["timeofday"] != "night" or attributes["scene"] not in {"city street", "highway", "residential"}:
                continue
            if box_labels.get(photo, set()) & CANDIDATE_BOX_LABELS:
                continue
            objects = info["frames"][0]["objects"]
            candidates.append({
                "photo": photo, "group": photo.split("-")[0], "scene": attributes["scene"],
                "timeofday": attributes["timeofday"], "source_object_count": len(objects),
                "source_vehicle_count": source_vehicle_count.get(photo, 0),
                "cached_two_wheeler_or_other_labels": ";".join(sorted(box_labels.get(photo, set()) & (VEHICLE_LABELS - CANDIDATE_BOX_LABELS))),
                "candidate_rule": "night road scene and cached revised boxes contain no bus/car/train/truck; two-wheelers reviewed visually",
                "image_path": (PHOTOS / photo).as_posix(), "width": "", "height": "", "bytes": "", "sha256": "",
            })
    if len(candidates) != 58:
        raise RuntimeError(f"Expected 58 broad candidates, got {len(candidates)}")
    write_csv(OUT, candidates)
    with urllib.request.urlopen(urllib.request.Request(IMAGE_ZIP, method="HEAD"), timeout=60) as response:
        size = int(response.headers["Content-Length"])
    with ZipFile(RemoteReader(IMAGE_ZIP, size)) as archive:
        for index, row in enumerate(candidates, 1):
            target = PHOTOS / row["photo"]
            if not target.is_file():
                temporary = PHOTOS / "all" / "100k" / "val" / row["photo"]
                archive.extract(f"100k/val/{row['photo']}", PHOTOS / "all")
                temporary.replace(target)
                print(f"downloaded {row['photo']}", flush=True)
            with Image.open(target) as image:
                row["width"], row["height"] = image.size
            row["bytes"] = target.stat().st_size
            row["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            if index % 10 == 0:
                write_csv(OUT, candidates)
                print(f"saved {index}/58", flush=True)
    write_csv(OUT, candidates)
    print(f"complete images={len(candidates)}", flush=True)


if __name__ == "__main__":
    main()
