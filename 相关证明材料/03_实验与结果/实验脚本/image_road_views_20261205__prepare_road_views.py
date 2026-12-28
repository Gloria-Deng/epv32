"""Prepare independent road photos with matched square inputs for PYNQ-Z2."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
from diagnose_cifar_transfer import table
from prepare_cifar_coco import center_on_object, intersects
from prepare_cifar_shift import normalize, small_rgb
from road_crop import RESAMPLE, center_square, fixed_square, pixels, select_square


FISHEYE = "https://huggingface.co/datasets/Voxel51/fisheye8k/resolve/main/"
BDD = "https://huggingface.co/datasets/Hanshiya/bdd100k/resolve/main/"
DRONE_CLASSES = {3: "Bicycle", 4: "Car", 5: "Van", 6: "Truck", 7: "Tricycle", 8: "Tricycle",
                 9: "Bus", 10: "Motor", 11: "Other"}
TARGETS = {"Car": 1, "Truck": 9}
VIEWS = ("ordinary", "center_zoom", "detail_crop", "label_crop")


@dataclass(frozen=True)
class Frame:
    filename: str
    camera: str
    segment: str
    frame: int
    width: int
    height: int
    box: tuple
    label: int
    coverage: float


def dominant(objects, width, height):
    side = min(width, height)
    left, top = (width-side)/2, (height-side)/2
    extent = (left, top, left+side, top+side)
    ranked = sorted(((intersects(box, extent), label, box, suitable)
                     for label, box, suitable in objects), reverse=True)
    if not ranked:
        return None
    visible, group, box, suitable = ranked[0]
    if group not in TARGETS or not suitable or min(box[2:]) < 24:
        return None
    if visible < max(.008*side**2, .80*box[2]*box[3]):
        return None
    if any(other != group and area >= .50*visible for area, other, _, _ in ranked[1:]):
        return None
    return box, TARGETS[group], visible/side**2


def fisheye_frames(metadata):
    with metadata.open(encoding="utf-8") as source:
        samples = json.load(source)["samples"]
    for row in samples:
        if "test" not in row["tags"]:
            continue
        width, height = (row["metadata"][key] for key in ("width", "height"))
        objects = []
        for obj in row["detections"]["detections"]:
            if obj["label"] not in ("Car", "Truck", "Bus", "Bike"):
                continue
            x, y, w, h = obj["bounding_box"]
            objects.append((obj["label"], (x*width, y*height, w*width, h*height), not obj["iscrowd"]))
        match = dominant(objects, width, height)
        if match:
            camera, position, index = Path(row["filepath"]).stem.split("_")
            yield Frame(row["filepath"], camera, f"{camera}_{position}", int(index), width, height, *match)


def drone_frames(archive, split):
    for filename in sorted(archive.namelist()):
        if "/annotations/" not in filename or not filename.endswith(".txt"):
            continue
        item = filename.replace("/annotations/", "/images/").removesuffix(".txt")+".jpg"
        with archive.open(item) as stream, Image.open(stream) as image:
            width, height = image.size
        objects = []
        for line in archive.read(filename).decode("utf-8").splitlines():
            x, y, w, h, enabled, category, truncation, occlusion = map(int, line.split(",")[:8])
            if enabled and category in DRONE_CLASSES:
                objects.append((DRONE_CLASSES[category], (x, y, w, h), truncation < 2 and occlusion < 2))
        match = dominant(objects, width, height)
        if match:
            camera, index, *_ = Path(item).stem.split("_")
            yield Frame(item, f"{split}_{camera}", f"{split}_{camera}", int(index), width, height, *match)


def dashcam_frames(metadata):
    with metadata.open(encoding="utf-8") as source:
        samples = json.load(source)["samples"]
    for row in samples:
        scene = row["scene"]["label"]
        if scene not in ("city street", "highway", "residential"):
            continue
        width, height = (row["metadata"][key] for key in ("width", "height"))
        objects = []
        for obj in row["detections"]["detections"]:
            if obj["label"] not in ("car", "truck", "bus", "train", "bike", "motor"):
                continue
            x, y, w, h = obj["bounding_box"]
            objects.append((obj["label"].title(), (x*width, y*height, w*width, h*height),
                            not (obj["occluded"] or obj["truncated"])))
        match = dominant(objects, width, height)
        if match:
            clip = Path(row["filepath"]).stem.split("-")[0]
            yield Frame(row["filepath"], f'{scene} / {row["timeofday"]["label"]}', clip, 0,
                        width, height, *match)


def remote_photo(filename, base=FISHEYE):
    for attempt in range(3):
        try:
            response = requests.get(base+quote(filename), timeout=30)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def candidates(frames, cap):
    buckets = defaultdict(list)
    for row in frames:
        buckets[row.label, row.camera].append(row)
    rng = np.random.default_rng(20261287)
    selected = []
    for rows in buckets.values():
        history = defaultdict(list)
        for index in rng.permutation(len(rows)):
            frame = rows[index]
            if any(abs(frame.frame-old) < 12 for old in history[frame.segment]):
                continue
            history[frame.segment].append(frame.frame)
            selected.append(frame)
            if sum(map(len, history.values())) == cap:
                break
    return selected


def decoded(frame, read):
    with Image.open(BytesIO(read(frame.filename))) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.size != (frame.width, frame.height):
        raise ValueError(f"Image and bounding boxes have different source sizes: {frame.filename}")
    return image


def collect(frames, read, source, choices):
    views, manifest, thumbnails = [], [], []
    timings = []
    frames = tuple(frames)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(frames), 16):
            batch = frames[i:i+16]
            for frame, image in zip(batch, pool.map(lambda item: decoded(item, read), batch), strict=True):
                normal = center_square(image)
                start = perf_counter_ns()
                ordinary = pixels(image, normal)
                ordinary_ms = (perf_counter_ns()-start)/1e6
                target = center_on_object(frame.box, *image.size)
                labeled = pixels(image, target)
                thumb = small_rgb(np.stack((ordinary, labeled)))
                key = normalize(thumb)
                mirror = normalize(thumb[:, :, ::-1])
                if thumbnails:
                    earlier = np.asarray(thumbnails)
                    near = np.all(np.einsum("nfd,fd->nf", earlier, key) >= .995, axis=1)
                    flipped = np.all(np.einsum("nfd,fd->nf", earlier, mirror) >= .995, axis=1)
                    if np.any(near | flipped):
                        continue
                thumbnails.append(key)
                center = fixed_square(image, choices["center"])
                start = perf_counter_ns()
                detail = select_square(image, choices["scales"], choices["bias"], choices["lift"])
                focused = pixels(image, detail)
                detail_ms = (perf_counter_ns()-start)/1e6
                views.append((ordinary, pixels(image, center), focused, labeled))
                if len(manifest) % 17 == 0:
                    np.testing.assert_array_equal(ordinary, np.asarray(ImageOps.fit(image, (32, 32), method=RESAMPLE)))
                original_area = frame.box[2]*frame.box[3]
                keep_center = intersects(frame.box, center)/original_area
                keep_detail = intersects(frame.box, detail)/original_area
                manifest.append(dict(source=source, camera=frame.camera, segment=frame.segment, frame=frame.frame,
                                     photo=Path(frame.filename).name, label=frame.label, area=frame.coverage,
                                     center_kept=keep_center, detail_kept=keep_detail, detail_used=int(detail != normal),
                                     detail_scale=(detail[2]-detail[0])/(normal[2]-normal[0])))
                timings.append(dict(source=source, photo=Path(frame.filename).name,
                                    ordinary_ms=ordinary_ms, detail_ms=detail_ms))
    print(source, len(views), Counter(item["label"] for item in manifest), flush=True)
    return np.asarray(views), manifest, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("selection", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--fisheye", type=Path)
    parser.add_argument("--drone", type=Path)
    parser.add_argument("--drone-validation", type=Path)
    parser.add_argument("--dashcam", type=Path)
    parser.add_argument("--drone-split", default="test-dev")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.selection.open(encoding="utf-8-sig") as source:
        row = next(csv.DictReader(source))
    choices = dict(center=float(row["center"]), scales=tuple(float(s) for s in row["scales"].split("/")),
                   bias=float(row["bias"]), lift=float(row["lift"]))
    groups = []
    if args.fisheye:
        groups.append(collect(candidates(fisheye_frames(args.fisheye), 32), remote_photo, "FishEye8K", choices))
    if args.drone:
        with ZipFile(args.drone) as drone:
            groups.append(collect(candidates(drone_frames(drone, args.drone_split), 10), drone.read,
                                  "VisDrone", choices))
    if args.drone_validation:
        with ZipFile(args.drone_validation) as drone:
            groups.append(collect(candidates(drone_frames(drone, "validation"), 10), drone.read,
                                  "VisDrone validation", choices))
    if args.dashcam:
        groups.append(collect(candidates(dashcam_frames(args.dashcam), 15), partial(remote_photo, base=BDD),
                              "BDD100K", choices))
    data = np.concatenate([images for images, _, _ in groups])
    manifest = [row for _, photos, _ in groups for row in photos]
    labels = np.array([row["label"] for row in manifest])
    table(args.out/"photos.csv", manifest)
    table(args.out/"host_preprocess.csv", [row for _, _, times in groups for row in times])
    count = len(labels)
    table(args.out/"ranges.csv", [dict(view=view, first=i*count, last=(i+1)*count) for i, view in enumerate(VIEWS)])
    np.savez_compressed(args.out/"road.npz", images=np.concatenate([data[:, i] for i in range(len(VIEWS))]),
                        labels=np.tile(labels, len(VIEWS)))


if __name__ == "__main__":
    main()
