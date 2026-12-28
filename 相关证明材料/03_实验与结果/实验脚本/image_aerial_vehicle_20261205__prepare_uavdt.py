"""Use official UAVDT test videos and at most one frame per tracked vehicle."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import struct
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import requests

from prepare_aerial import LOCATOR, ReferenceLocator, decoded_rgb, main_vehicle, make_views, read, write


ARCHIVE = "https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/resolve/main/UAV-benchmark-M.zip"
CATALOG = (6785488110, 6790452112)


def payload(first, last):
    address = ARCHIVE + f"?download=true&start={first}"
    for attempt in range(3):
        try:
            with requests.get(address, headers={"Range": f"bytes={first}-{last}"},
                              timeout=30, stream=True) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {first}-{last}/"):
                    raise OSError(f"Unexpected response for UAVDT range {first} to {last}")
                return response.content
        except OSError:
            if attempt == 2:
                raise


def index(stored):
    if not stored.exists():
        stored.write_bytes(payload(*CATALOG))
    data = stored.read_bytes()
    cursor = 0
    members = {}
    while data[cursor:cursor + 4] == b"PK\x01\x02":
        method = struct.unpack_from("<H", data, cursor + 10)[0]
        crc, packed_size, _ = struct.unpack_from("<3L", data, cursor + 16)
        n, extra, comment = struct.unpack_from("<3H", data, cursor + 28)
        offset = struct.unpack_from("<L", data, cursor + 42)[0]
        start = cursor + 46
        name = PurePosixPath(data[start:start + n].decode("utf8"))
        if offset == 0xffffffff:
            offset = struct.unpack_from("<Q", data, start + n + 4)[0]
        if name.suffix == ".jpg":
            recording = name.parent.name
            number = int(name.stem.removeprefix("img"))
            members[(recording, number)] = (offset, packed_size, method, crc)
        cursor = start + n + extra + comment
    return members


def original_photo(member):
    offset, packed_size, method, checksum = member
    data = payload(offset, offset + packed_size + 255)
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("Unexpected UAVDT local ZIP entry")
    name, extra = struct.unpack_from("<2H", data, 26)
    begin = 30 + name + extra
    compressed = data[begin:begin + packed_size]
    body = zlib.decompress(compressed, -15) if method == 8 else compressed
    if zlib.crc32(body) != checksum:
        raise ValueError("The UAVDT JPEG did not match its ZIP record")
    return body


def test_attributes(archive):
    groups = {}
    for p in archive.namelist():
        if "/test/" not in p or not p.endswith("_attr.txt"):
            continue
        group = PurePosixPath(p).stem.removesuffix("_attr").strip()
        values = tuple(int(value) for value in archive.read(p).decode("ascii").strip().split(","))
        groups[group] = dict(camera=("bird" if values[8] else "side" if values[7] else "front"),
                             light=("night" if values[1] else "fog" if values[2] else "day"))
    return groups


def annotations(archive, groups):
    scenes = defaultdict(lambda: defaultdict(list))
    mapping = {1: 1, 2: 9, 3: 7}
    for item in archive.namelist():
        if not item.endswith("_gt_whole.txt"):
            continue
        group = PurePosixPath(item).stem.removesuffix("_gt_whole")
        if group not in groups:
            continue
        for row in archive.read(item).decode("ascii").splitlines():
            number, track, x, y, w, h, out, occult, label = map(int, row.split(","))
            if label in mapping:
                scenes[group][number].append((mapping[label], (x, y, w, h), out == 1 and occult <= 2, track))
    return scenes


def selected_tracks(boxes, sensor, seen):
    selected = main_vehicle([row[:3] for row in boxes], sensor)
    if selected is None:
        return None
    label, bounds = selected
    width, height = sensor
    side = min(sensor)
    origin = ((width - side) / 2, (height - side) / 2)
    for category, (x, y, w, h), _, track in boxes:
        actual = ((x - origin[0]) / side, (y - origin[1]) / side, w / side, h / side)
        if label == category and bounds == actual and track not in seen:
            return track, label, bounds
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-view", type=int, default=60)
    args = parser.parse_args()
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    source = index(args.catalog)
    with ZipFile(args.attributes) as archive:
        groups = test_attributes(archive)
    with ZipFile(args.annotations) as archive:
        scenes = annotations(archive, groups)
    generator = np.random.default_rng(9151)
    chosen = read(args.policy)[0]
    events, images = [], defaultdict(list)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5,
                               allow_spinning=False)
    queues = defaultdict(lambda: defaultdict(list))
    for group in sorted(scenes):
        records = scenes[group]
        camera = groups[group]["camera"]
        possible = sorted(n for n in records if (group, n) in source)
        if not possible:
            continue
        with Image.open(BytesIO(original_photo(source[group, possible[0]]))) as image:
            size = image.size
        taken, seen = [], set()
        for position in generator.permutation(len(possible)):
            n = possible[position]
            if any(abs(n - former) < 12 for former in taken):
                continue
            match = selected_tracks(records[n], size, seen)
            if match is None:
                continue
            track, label, bounds = match
            queues[camera, label][group].append((group, n, track, label, bounds, size))
            seen.add(track)
            taken.append(n)
        print(group, camera, len(taken), flush=True)
    planned = []
    for groups_in_class in queues.values():
        videos = list(groups_in_class.values())
        evenly_spaced = [video[i] for i in range(max(map(len, videos)))
                         for video in videos if i < len(video)]
        planned.extend(evenly_spaced[:args.per_view])
    print("UAVDT class and view", dict(Counter((groups[group]["camera"], label)
                                              for group, _, _, label, _, _ in planned)), flush=True)

    def load_photo(row):
        group, number = row[:2]
        path = photos / f"{group}_{number:06}.jpg"
        if not path.exists():
            path.write_bytes(original_photo(source[group, number]))
        return path

    with ThreadPoolExecutor(max_workers=9) as workers:
        paths = workers.map(load_photo, planned)
        for i, ((group, number, track, label, box, expected_size), path) in enumerate(
                zip(planned, paths, strict=True), start=1):
            with Image.open(path) as stored:
                photo = decoded_rgb(stored)
                if photo.size != expected_size:
                    raise ValueError(f"Unexpected cropped frame size in {group}")
                options, stats = make_views(photo, box, locator, chosen, generator)
            events.append(dict(source="UAVDT", group=group, frame=number, track=track,
                               photo=path.name, local_photo=str(path), label=label,
                               annotated_area=box[2] * box[3], **groups[group], **stats))
            for name, pixels in options.items():
                images[name].append(pixels)
            if i % 40 == 0 or i == len(planned):
                print("UAVDT photos", i, len(planned), flush=True)
    write(args.out / "photos.csv", events)
    np.savez_compressed(args.out / "inputs.npz", labels=[row["label"] for row in events],
                        **{name: np.stack(stack) for name, stack in images.items()})


if __name__ == "__main__":
    main()
