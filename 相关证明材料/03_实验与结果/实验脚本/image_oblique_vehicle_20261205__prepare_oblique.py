"""Build matched vehicle views from UAVDT and held-out DroneVehicle imagery."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests

from framing import MIN_CONFIDENCE, estimates


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_aerial_vehicle_20261205"), str(BENCH / "image_object_background_20261205")]
from prepare_aerial import LOCATOR, ReferenceLocator, aerial_detail, decoded_rgb, detail, geometries, main_vehicle, write
from prepare_songdo import RemoteZip, jpeg_entry
from prepare_uavdt import annotations, index, original_photo


DRONE_ROOT = "https://huggingface.co/datasets/nonameplease/DroneVehicleNoBorder/resolve/main"
DRONE_SIZES = {"test": 915848206, "val": 148955085}
CLASSES = {"car": 1, "truck": 9, "freight_car": 5, "bus": 7, "van": 5}
DEV_SITES = frozenset(("M01", "M10", "M12"))
HELD_SITES = frozenset(("M13",))


@dataclass(frozen=True)
class Candidate:
    source: str
    group: str
    track: str
    frame: int
    image: str
    label: int
    box: tuple


def sides(archive, split):
    result = {}
    for name in archive.namelist():
        if f"/{split}/" not in name or not name.endswith("_attr.txt"):
            continue
        group = PurePosixPath(name).stem.removesuffix("_attr").strip()
        flags = [int(value) for value in archive.read(name).decode().strip().split(",")]
        if flags[7] and not flags[8]:
            result[group] = dict(camera="side")
    return result


def normal_box(box, size):
    x, y, w, h = box
    span = min(size)
    return ((x - (size[0] - span) / 2) / span, (y - (size[1] - span) / 2) / span, w / span, h / span)


def valid_target(box):
    x, y, w, h = box
    return x >= 0 and y >= 0 and x + w <= 1 and y + h <= 1 and min(w, h) >= .018


def proximity(box):
    x, y, w, h = box
    return (w * h) ** .25 * np.exp(-16 * ((x + w / 2 - .5) ** 2 + (y + h / 2 - .5) ** 2))


def choose_video(group, frames, native, partition):
    candidates = defaultdict(list)
    for frame, objects in frames.items():
        ranked = [row[:3] for row in objects]
        main = main_vehicle(ranked, native)
        for label, bounds, visible, track in objects:
            if label not in (1, 9) or not visible:
                continue
            box = normal_box(bounds, native)
            if not valid_target(box):
                continue
            is_main = bool(main and main == (label, box))
            name = "UAVDT side main" if is_main else "UAVDT side marked target"
            if partition == "fresh":
                name = "UAVDT reserved side main" if is_main else "UAVDT reserved side marked target"
            sample = Candidate(name, group, str(track), frame, f"{group}_{frame:06}.jpg", label, box)
            candidates[track].append((is_main, proximity(box), sample))
    limit = 3 if partition == "train" else 1
    for records in candidates.values():
        chosen = []
        for _, _, sample in sorted(records, key=lambda item: item[:2], reverse=True):
            if any(abs(sample.frame - previous.frame) < 70 for previous in chosen):
                continue
            chosen.append(sample)
            yield sample
            if len(chosen) == limit:
                break


def balance(candidates, maximum):
    by_label = defaultdict(lambda: defaultdict(list))
    for item in candidates:
        by_label[item.label][item.group].append(item)
    for groups in by_label.values():
        videos = list(groups.values())
        spaced = (video[i] for i in range(max(map(len, videos))) for video in videos if i < len(video))
        yield from list(spaced)[:maximum]


def prepare_uavdt(args):
    root = args.source_dir
    members = index(root / "uavdt_official_catalog.bin")
    with ZipFile(root / "uavdt-attributes.zip") as data:
        cameras = sides(data, "test" if args.partition == "test" else "train")
    if args.partition == "fresh":
        cameras = {key: attrs for key, attrs in cameras.items() if key[:3] in HELD_SITES}
    elif args.partition != "test":
        cameras = {key: attrs for key, attrs in cameras.items()
                   if (key[:3] in DEV_SITES) == (args.partition == "dev")}
    annotations_path = root / "uavdt-annotations.zip"
    if not annotations_path.is_file():
        annotations_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip"
    with ZipFile(annotations_path) as data:
        videos = annotations(data, cameras)
    videos = {group: {frame: boxes for frame, boxes in data.items() if (group, frame) in members}
              for group, data in videos.items()}

    def native_size(group):
        with Image.open(BytesIO(original_photo(members[group, min(videos[group])]))) as source:
            return source.size

    with ThreadPoolExecutor(max_workers=8) as workers:
        grids = dict(zip(videos, workers.map(native_size, videos), strict=True))
    candidates = [item for group, frames in videos.items()
                  for item in choose_video(group, frames, grids[group], args.partition)]
    used = set()
    chosen = []
    for item in sorted(balance(candidates, args.per_label), key=lambda sample: sample.label, reverse=True):
        key = item.group, item.frame
        if key not in used:
            used.add(key)
            chosen.append(item)
    return chosen, lambda item: original_photo(members[item.group, item.frame])


def drone_bytes(offset, length, subset):
    end = offset + length - 1
    headers = {"Range": f"bytes={offset}-{end}"}
    for attempt in range(3):
        try:
            with requests.get(f"{DRONE_ROOT}/{subset}.zip?download=true&start={offset}", headers=headers,
                              timeout=30, stream=True) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{DRONE_SIZES[subset]}":
                    raise OSError(f"Unexpected DroneVehicle response for {offset}-{end}")
                return response.content
        except OSError:
            if attempt == 2:
                raise


def records_drone(path):
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    labels = {row["id"]: CLASSES[row["name"]] for row in data["categories"]}
    targets = defaultdict(list)
    for row in data["annotations"]:
        targets[row["image_id"]].append((labels[row["category_id"]], row["bbox"], not row.get("iscrowd")))
    return data["images"], targets


def prepare_drone(args):
    images, targets = records_drone(args.annotations)
    generator = np.random.default_rng(20261271)
    candidates = []
    kept = set()
    counts = Counter()
    per_group = Counter()
    for fallback in (False, True):
        for i in generator.permutation(len(images)):
            row = images[i]
            frame = row["id"]
            if any(abs(frame - other) < 8 for other in kept):
                continue
            native = (row["width"], row["height"])
            label_set = targets[frame]
            target = main_vehicle(label_set, native, truck_crop=fallback)
            if target is None:
                continue
            label, box = target
            if not valid_target(box):
                continue
            group = f"frames_{(frame // 100) * 100:05d}"
            key = fallback, label
            if counts[key] >= args.per_label or per_group[key, group] >= 6:
                continue
            source = "DroneVehicle marked truck" if fallback else "DroneVehicle main"
            candidates.append(Candidate(source, group, "", frame, row["file_name"], label, box))
            counts[key] += 1
            per_group[key, group] += 1
            kept.add(frame)
    fetch = partial(drone_bytes, subset=args.subset)
    with ZipFile(RemoteZip(DRONE_SIZES[args.subset], fetch)) as archive:
        rgb = {PurePosixPath(item.filename).name: item for item in archive.infolist()
               if f"{args.subset}/rgb/images/" in item.filename.lower() and item.filename.lower().endswith(".jpg")}
    if not rgb:
        raise ValueError("Could not locate the colour photos in the DroneVehicle test archive")
    return candidates, lambda item: jpeg_entry(rgb[item.image], fetch)


def render(photo, subject, locator, generator, training):
    x, y, w, h = subject.box
    mark = (x + w / 2, y + h / 2, w, h, 1.)
    views = dict(marked=aerial_detail(photo, mark, .20))
    geometry = {}
    if training:
        jitter = np.asarray(mark)
        jitter[:2] += generator.uniform(-.16, .16, 2) * (w, h)
        jitter[2:4] *= generator.uniform(.88, 1.21, 2)
        views["jitter"] = aerial_detail(photo, jitter, .20)
    old = locator.locate_box(photo)
    views["current"] = detail(photo, old)
    geometry["current_coverage"], geometry["current_center_correct"] = geometries(subject.box, old, .45)
    for name, box in estimates(locator, photo).items():
        views[name] = aerial_detail(photo, box, MIN_CONFIDENCE)
        geometry[f"{name}_coverage"], geometry[f"{name}_center_correct"] = geometries(
            subject.box, box, MIN_CONFIDENCE)
    return views, geometry


def prepare(args, candidates, fetch):
    raw = args.out / "photos"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261272)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    photo_rows, images = [], defaultdict(list)

    def cached(item):
        target = raw / item.image
        if not target.is_file():
            target.write_bytes(fetch(item))
        return target

    counts = Counter((item.source, item.label) for item in candidates)
    print(args.out.name, dict(counts), len({item.group for item in candidates}), flush=True)
    training = (getattr(args, "partition", "") == "train" or getattr(args, "subset", "") == "val")
    with ThreadPoolExecutor(max_workers=8) as workers:
        paths = workers.map(cached, candidates)
        for number, (item, file) in enumerate(zip(candidates, paths, strict=True), 1):
            with Image.open(file) as original:
                photo = decoded_rgb(original)
                rendered, geometry = render(photo, item, locator, rng, training)
            for view, pixels32 in rendered.items():
                images[view].append(pixels32)
            photo_rows.append(dict(source=item.source, group=item.group, frame=item.frame, track=item.track,
                                   photo=item.image, label=item.label, camera="side" if args.dataset == "uavdt"
                                   else "aerial RGB", annotated_area=item.box[2] * item.box[3], **geometry))
            if number % 40 == 0 or number == len(candidates):
                print(args.out.name, number, flush=True)
    write(args.out / "photos.csv", photo_rows)
    np.savez_compressed(args.out / "inputs.npz", labels=[row["label"] for row in photo_rows],
                        **{view: np.stack(pixels32) for view, pixels32 in images.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="dataset", required=True)
    uavdt = modes.add_parser("uavdt")
    uavdt.add_argument("--source-dir", type=Path, required=True)
    uavdt.add_argument("--partition", choices=("train", "dev", "test", "fresh"), required=True)
    drone = modes.add_parser("drone")
    drone.add_argument("--annotations", type=Path, required=True)
    drone.add_argument("--subset", choices=("test", "val"), default="test")
    for mode in (uavdt, drone):
        mode.add_argument("--out", type=Path, required=True)
        mode.add_argument("--per-label", type=int, default=90)
    args = parser.parse_args()
    prepare(args, *(prepare_uavdt(args) if args.dataset == "uavdt" else prepare_drone(args)))


if __name__ == "__main__":
    main()
