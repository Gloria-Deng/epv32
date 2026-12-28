"""Build BDD training, development, and new replay groups from annotated frames."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import ImageOps

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_road_views_20261205"))
from prepare_road_views import BDD, Frame, decoded, dominant, remote_photo
from road_crop import RESAMPLE, pixels

sys.path.insert(0, str(BENCH.parents[1]/"tools"))
from diagnose_cifar_transfer import table
from prepare_cifar_coco import center_on_object
from prepare_cifar_shift import normalize, small_rgb


TRAIN = "https://huggingface.co/datasets/ChaymaeRami/BDD100kSubset/resolve/main/data/images_100k/100k/train/"
SCENES = ("city street", "highway", "residential")
VEHICLES = ("car", "truck", "bus", "train", "bike", "motor")


def picture_prefix(name):
    return Path(name).stem.split("-")[0]


def archive_names(archive, split):
    return {Path(name).stem+".jpg": name for name in archive.namelist()
            if f"/{split}/" in name and name.endswith(".json")}


def training_frames(archive, names, excluded, shards):
    first = [row["first"] for row in shards]
    for filename, member in sorted(names.items()):
        group = picture_prefix(filename)
        if group in excluded:
            continue
        doc = json.loads(archive.read(member))
        attr = doc["attributes"]
        scene = attr["scene"]
        if scene not in SCENES:
            continue
        objects = []
        for obj in doc["frames"][0]["objects"]:
            if obj["category"] not in VEHICLES:
                continue
            b = obj["box2d"]
            qualified = not (obj["attributes"]["occluded"] or obj["attributes"]["truncated"])
            objects.append((obj["category"].title(), (b["x1"], b["y1"], b["x2"]-b["x1"], b["y2"]-b["y1"]),
                            qualified))
        match = dominant(objects, 1280, 720)
        if match:
            shard = shards[bisect_right(first, filename)-1]["shard"]
            yield Frame(f"{shard}/{filename}", f'{scene} / {attr["timeofday"]}', group, 0, 1280, 720, *match)


def held_frames(samples, original, excluded):
    for row in samples:
        name = Path(row["filepath"]).name
        group = picture_prefix(name)
        if group in excluded or name not in original:
            continue
        scene = row["scene"]["label"]
        if scene not in SCENES:
            continue
        width, height = (row["metadata"][key] for key in ("width", "height"))
        objects = []
        for obj in row["detections"]["detections"]:
            if obj["label"] not in VEHICLES:
                continue
            x, y, w, h = obj["bounding_box"]
            objects.append((obj["label"].title(), (x*width, y*height, w*width, h*height),
                            not (obj["occluded"] or obj["truncated"])))
        match = dominant(objects, width, height)
        if match:
            yield Frame(row["filepath"], f'{scene} / {row["timeofday"]["label"]}', group, 0, width, height, *match)


def ordered_samples(frames, seed):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for frame in frames:
        size = "near" if frame.coverage > .075 else "small"
        buckets[frame.label, frame.camera, size].append(frame)
    for label in (9, 1):
        orders = deque(deque(rows[i] for i in rng.permutation(len(rows)))
                       for key, rows in sorted(buckets.items()) if key[0] == label)
        while orders:
            queue = orders.popleft()
            yield queue.popleft()
            if queue:
                orders.append(queue)


def photo_pair(frame, read, cache):
    stored = cache/(Path(frame.filename).stem+".npy")
    if stored.is_file():
        return np.load(stored)
    photo = decoded(frame, read)
    ordinary = np.asarray(ImageOps.fit(photo, (32, 32), method=RESAMPLE))
    expanded = pixels(photo, center_on_object(frame.box, *photo.size))
    pair = np.stack((ordinary, expanded))
    pending = stored.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.save(stream, pair)
    pending.replace(stored)
    return pair


def remove_similar(pair, previous):
    small = small_rgb(np.stack(pair))
    key, mirror = normalize(small), normalize(small[:, :, ::-1])
    if previous:
        earlier = np.asarray(previous)
        same = np.all(np.einsum("nfd,fd->nf", earlier, key) >= .995, axis=1)
        flipped = np.all(np.einsum("nfd,fd->nf", earlier, mirror) >= .995, axis=1)
        if np.any(same | flipped):
            return True
    previous.append(key)
    return False


def partition(name, frames, read, maximum, seed, work, previous, occupied):
    counts = Counter()
    ordinary, expanded, manifest = [], [], []
    iterator = iter(ordered_samples(frames, seed))
    cache = work/"prepared_photos"
    cache.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        while min(counts[1], counts[9]) < maximum:
            batch = []
            pending = set()
            for frame in iterator:
                if frame.segment in occupied or frame.segment in pending or counts[frame.label] >= maximum:
                    continue
                batch.append(frame)
                pending.add(frame.segment)
                if len(batch) == 32:
                    break
            if not batch:
                break
            results = pool.map(partial(photo_pair, read=read, cache=cache), batch)
            for frame, pair in zip(batch, results, strict=True):
                if counts[frame.label] >= maximum or remove_similar(pair, previous):
                    continue
                counts[frame.label] += 1
                occupied.add(frame.segment)
                ordinary.append(pair[0])
                expanded.append(pair[1])
                manifest.append(dict(partition=name, photo=Path(frame.filename).name, group=frame.segment,
                                     road_and_time=frame.camera, label=frame.label, area=frame.coverage))
    labels = np.array([row["label"] for row in manifest])
    np.savez_compressed(work/f"{name}.npz", images=np.stack(ordinary), closeups=np.stack(expanded), labels=labels)
    print(name, dict(counts), "images", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("labels", "shards", "val-metadata", "past-manifest", "past-photos", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.shards.open(encoding="utf-8-sig") as stream:
        shards = list(csv.DictReader(stream))
    with args.val_metadata.open(encoding="utf-8") as stream:
        validation_meta = json.load(stream)["samples"]
    with args.past_manifest.open(encoding="utf-8-sig") as stream:
        seen = {row["segment"] for row in csv.DictReader(stream)}
    source_validation = {picture_prefix(row["filepath"]) for row in validation_meta}
    with ZipFile(args.labels) as labels:
        training = list(training_frames(labels, archive_names(labels, "train"), source_validation, shards))
        final = list(held_frames(validation_meta, archive_names(labels, "val"), seen))
    rng = np.random.default_rng(20261291)
    groups = sorted({frame.segment for frame in training})
    development = set(rng.choice(groups, len(groups)//5, replace=False))
    print("Eligible source photos", Counter(item.label for item in training), Counter(item.label for item in final),
          flush=True)
    known = []
    with np.load(args.past_photos) as prior:
        images = prior["images"].reshape(4, -1, 32, 32, 3)
        for pair in zip(images[0], images[3], strict=True):
            remove_similar(pair, known)
    held = partition("holdout", final, partial(remote_photo, base=BDD), 180, 20261292, args.out, known, seen)
    source = partial(remote_photo, base=TRAIN)
    dev = partition("development", [frame for frame in training if frame.segment in development],
                    source, 120, 20261293, args.out, known, seen)
    train = partition("training", [frame for frame in training if frame.segment not in development],
                      source, 520, 20261294, args.out, known, seen)
    table(args.out/"partitions.csv", train+dev+held)


if __name__ == "__main__":
    main()
