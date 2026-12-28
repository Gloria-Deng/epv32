"""Prepare annotated road photos for single-vehicle crop training and evaluation."""

import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlencode
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from vehicle_locator import preview

BENCH = Path(__file__).resolve().parents[1]
for study in ("image_balanced_training_20261205", "image_domain_train_20261205"):
    sys.path.insert(0, str(BENCH/study))
from board_domains import load_csv, save_csv
from prepare_a2d2 import BUCKET, primary_vehicle, request
from prepare_bdd import TRAIN, VEHICLES, dominant, remove_similar
from road_crop import pixels
from road_crop import RESAMPLE, center_square


TRAIN_BOXES = TRAIN.replace("images_100k", "labels")
OFFICIAL_IMAGES = "http://128.32.162.150/bdd100k/bdd100k_images_100k.zip"
IRUVD_VEHICLES = {0: "Truck", 3: "Tempo", 4: "Car", 5: "Jeep", 6: "Toto",
                  7: "ERickshaw", 8: "AutoRickshaw", 9: "Bus", 10: "Van", 13: "Taxi"}
IRUVD_FILE = "18mhVcvKKPdPkkcBUWYQVcWhuGlgbmx7V"


def source_file(url, path):
    if not path.is_file():
        payload = request(url)
        path.write_bytes(payload)
    return path


def single(row, path, match):
    box, label, coverage = match
    if int(row["label"]) != label:
        raise ValueError(f"Unexpected target label in {path.name}")
    with Image.open(path) as stored:
        image = ImageOps.exif_transpose(stored).convert("RGB")
    left, top, right, _ = center_square(image)
    side = right-left
    x, y, w, h = box
    target = np.array([(x-left)/side, (y-top)/side, w/side, h/side], dtype=np.float32)
    return preview(image), target, {**row, "local_photo": path.as_posix(), "label": label, "area": coverage}


def bdd_train(row, cache, shards):
    name = row["photo"]
    starts, folders = shards
    folder = folders[bisect_right(starts, name)-1]
    member = f"{folder}/{name}"
    annotation = source_file(TRAIN_BOXES+quote(member[:-4]+".json"), cache/(name[:-4]+".json"))
    doc = json.loads(annotation.read_bytes())
    objects = []
    for obj in doc["frames"][0]["objects"]:
        category = obj["category"]
        if category in VEHICLES:
            box = obj["box2d"]
            x, y = box["x1"], box["y1"]
            usable = not (obj["attributes"]["occluded"] or obj["attributes"]["truncated"])
            objects.append((category.title(), (x, y, box["x2"]-x, box["y2"]-y), usable))
    photo = source_file(TRAIN+quote(member), cache/name)
    return single(row, photo, dominant(objects, 1280, 720))


def bdd_held(row, cache, metadata, archive):
    info = metadata[row["photo"]]
    width, height = (info["metadata"][key] for key in ("width", "height"))
    objects = []
    for obj in info["detections"]["detections"]:
        if obj["label"] in VEHICLES:
            x, y, w, h = obj["bounding_box"]
            usable = not (obj["occluded"] or obj["truncated"])
            objects.append((obj["label"].title(), (x*width, y*height, w*width, h*height), usable))
    name = row["photo"]
    photo = cache/name
    if not photo.is_file():
        photo.write_bytes(archive.read(f"100k/val/{name}"))
    return single(row, photo, dominant(objects, width, height))


def a2d2(row, cache, annotations):
    target = primary_vehicle(row["annotation"], annotations)
    photo = source_file(BUCKET+"/"+quote(row["photo"]), cache/Path(row["photo"]).name)
    return single({**row, "group": row["sequence"]}, photo, target)


def iruvd_rows(archive, cache, limit):
    entries = []
    for entry in archive.namelist():
        if "/valid/labels/" not in entry or not entry.endswith(".txt"):
            continue
        lines = archive.read(entry).decode("utf-8").strip().splitlines()
        objects = [tuple(map(float, line.split())) for line in lines]
        mains = [(int(label), width*height) for label, _, _, width, height in objects if int(label) in (0, 4)]
        if mains and max(area for _, area in mains) >= .003:
            entries.append((entry, objects))
    rng = np.random.default_rng(20261424)
    chosen, known, groups = Counter(), [], {1: [], 9: []}
    for index in rng.permutation(len(entries)):
        entry, objects = entries[index]
        allowed = {0: chosen[9] < limit, 4: chosen[1] < limit}
        if not any(allowed.get(int(obj[0]), False) for obj in objects):
            continue
        key = Path(entry).stem
        member = entry.replace("/labels/", "/images/").removesuffix(".txt")+".jpg"
        photo = cache/(key+".jpg")
        if not photo.is_file():
            photo.write_bytes(archive.read(member))
        with Image.open(photo) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        vehicles = []
        for category, x, y, w, h in objects:
            name = IRUVD_VEHICLES.get(int(category))
            if name:
                vehicles.append((name, ((x-w/2)*width, (y-h/2)*height, w*width, h*height), True))
        target = dominant(vehicles, width, height)
        if target is None:
            continue
        box, label, _ = target
        number = int(key)
        if chosen[label] >= limit or any(abs(number-other) < 3 for other in groups[label]):
            continue
        x, y, w, h = box
        subject = np.asarray(ImageOps.fit(image.crop((x, y, x+w, y+h)), (32, 32), RESAMPLE))
        if remove_similar((pixels(image, center_square(image)), subject), known):
            continue
        groups[label].append(number)
        chosen[label] += 1
        if sum(chosen.values()) % 40 == 0:
            print("IRUVD accepted", dict(chosen), flush=True)
        yield single(dict(photo=member, group="IRUVD validation", label=label), photo, target)


def iruvd_remote():
    from fsspec import open as remote_open

    host = "https://drive.usercontent.google.com/download"
    page = request(host, {"id": IRUVD_FILE, "export": "download"}).decode("utf-8")
    query = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)">', page))
    return remote_open(host+"?"+urlencode(query), block_size=65536, client_kwargs={"trust_env": True})


def write_set(results, destination, name):
    images, boxes, data = zip(*results, strict=True)
    np.savez_compressed(destination/f"{name}.npz", previews=np.stack(images), boxes=np.stack(boxes),
                        labels=np.array([row["label"] for row in data]))
    save_csv(destination/f"{name}.csv", data)
    print(name, len(data), "photos", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("bdd_train", "bdd_held", "a2d2", "iruvd"))
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bdd-meta", type=Path)
    parser.add_argument("--iruvd-archive", type=Path)
    args = parser.parse_args()
    out = args.out
    cache = out/"photos"/args.source
    cache.mkdir(parents=True, exist_ok=True)
    if args.source == "iruvd":
        archive_stream = args.iruvd_archive.open("rb") if args.iruvd_archive else iruvd_remote()
        with archive_stream as stream:
            with ZipFile(stream) as archive:
                results = list(iruvd_rows(archive, cache, 90))
        write_set(results, out, args.source)
        return
    if args.source == "bdd_held":
        import fsspec

        rows = [row for row in load_csv(args.in_dir/"partitions.csv") if row["partition"] == "holdout"]
        meta = json.loads(args.bdd_meta.read_bytes())["samples"]
        lookup = {Path(row["filepath"]).name: row for row in meta}
        with fsspec.open(OFFICIAL_IMAGES, block_size=65536, client_kwargs={"trust_env": True}) as link:
            with ZipFile(link) as archive:
                results = [bdd_held(row, cache, lookup, archive) for row in rows]
        write_set(results, out, args.source)
        return
    with ThreadPoolExecutor(max_workers=24) as pool:
        if args.source == "bdd_train":
            refs = load_csv(args.in_dir/"partitions.csv")
            source_shards = load_csv(BENCH/"image_domain_train_20261205"/"shard_starts.csv")
            shards = tuple([row[key] for row in source_shards] for key in ("first", "shard"))
            prepare = partial(bdd_train, cache=cache, shards=shards)
            for subset in ("development", "training"):
                rows = [row for row in refs if row["partition"] == subset]
                write_set(list(pool.map(prepare, rows)), out, subset)
        else:
            rows = load_csv(args.in_dir/"a2d2_photos.csv")
            collect = partial(a2d2, cache=cache, annotations=args.in_dir/"boxes")
            write_set(list(pool.map(collect, rows)), out, args.source)


if __name__ == "__main__":
    main()
