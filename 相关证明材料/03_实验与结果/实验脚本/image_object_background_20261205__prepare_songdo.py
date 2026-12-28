"""Select independent original and annotated views from the Songdo Vision test images."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import struct
import sys
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import requests


AERIAL_STUDY = Path(__file__).resolve().parents[1] / "image_aerial_vehicle_20261205"
sys.path.insert(0, str(AERIAL_STUDY))
from prepare_aerial import LOCATOR, ReferenceLocator, decoded_rgb, main_vehicle, make_views, read, write


URL = "https://zenodo.org/records/21728430/files/test.zip?download=1"
ARCHIVE_SIZE = 3216450659
CLASSES = {"car": 1, "truck": 9, "bus": 7, "motorcycle": 6}


def download(offset, length):
    hi = offset + length - 1
    for attempt in range(3):
        try:
            with requests.get(f"{URL}&portion={offset}", headers={"Range": f"bytes={offset}-{hi}"},
                              timeout=30, stream=True) as response:
                response.raise_for_status()
                expected = f"bytes {offset}-{hi}/{ARCHIVE_SIZE}"
                if response.headers.get("Content-Range") != expected:
                    raise OSError(f"Songdo archive did not return the requested bytes {offset}-{hi}")
                return response.content
        except OSError:
            if attempt == 2:
                raise


class RemoteZip:
    def __init__(self, size=ARCHIVE_SIZE, fetch=download):
        self.size = size
        self.fetch = fetch
        self.position = 0
        self.cached = (0, b"")

    def seek(self, amount, where=0):
        base = (0, self.position, self.size)[where]
        self.position = base + amount
        if self.position < 0:
            raise OSError("Position before start of archive")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        position = self.position
        last = self.size if length < 0 else min(self.size, position + length)
        if position >= last:
            return b""
        first, body = self.cached
        if position < first or last > first + len(body):
            first = position
            stop = min(self.size, max(last, position + 65536))
            body = self.fetch(first, stop - first)
            self.cached = first, body
        self.position = last
        return body[position - first:last - first]


def jpeg_entry(entry, fetch=download):
    offset = entry.header_offset
    body = fetch(offset, entry.compress_size + 512)
    name_bytes, extra_bytes = struct.unpack_from("<HH", body, 26)
    beginning = 30 + name_bytes + extra_bytes
    encoded = body[beginning:beginning + entry.compress_size]
    pixels = zlib.decompress(encoded, -15) if entry.compress_type == 8 else encoded
    if zlib.crc32(pixels) != entry.CRC:
        raise OSError(f"Songdo archive image data incomplete for {entry.filename}")
    return pixels


def catalogue(annotation_file):
    content = json.loads(annotation_file)
    category = {int(row["id"]): CLASSES[row["name"].lower()] for row in content["categories"]}
    grouped = defaultdict(list)
    for row in content["annotations"]:
        grouped[row["image_id"]].append((category[row["category_id"]], row["bbox"], not row.get("iscrowd", 0)))
    return content["images"], grouped


def select(images, annotations, seed, budget):
    rng = np.random.default_rng(seed)
    counts = Counter()
    blocks = Counter()
    taken = set()
    selected = []
    for mode in ("central", "truck_crops"):
        for idx in rng.permutation(len(images)):
            row = images[idx]
            frame = int(Path(row["file_name"]).stem)
            region = str(frame // 100)
            if frame in taken:
                continue
            size = int(row["width"]), int(row["height"])
            target = main_vehicle(annotations[row["id"]], size, truck_crop=mode == "truck_crops")
            if target is None:
                continue
            label, box = target
            key = mode, label
            if counts[key] >= budget or blocks[key, region] >= 6:
                continue
            if any(abs(frame - other) < 10 for other in taken):
                continue
            counts[key] += 1
            blocks[key, region] += 1
            taken.add(frame)
            selected.append((mode, label, region, row["file_name"], box))
    print("Songdo retained test photos", dict(counts), flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--per-class", type=int, default=65)
    args = parser.parse_args()
    photo_dir = args.out / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    choice = read(args.policy)[0]
    rng = np.random.default_rng(20261268)
    result, arrays = [], defaultdict(list)
    with ZipFile(args.archive or RemoteZip()) as source:
        annotation_name = next(name for name in source.namelist() if name.endswith("coco_annotations.json"))
        entries = {PurePosixPath(info.filename).name: info for info in source.infolist()
                   if info.filename.endswith(".jpg")}
        images, annotations = catalogue(source.read(annotation_name))
        chosen = select(images, annotations, 20261267, args.per_class)

        def load_photo(row):
            name = row[3]
            path = photo_dir / name
            if not path.exists():
                info = entries[name]
                path.write_bytes(source.read(info) if args.archive else jpeg_entry(info))
            return path

        with ThreadPoolExecutor(max_workers=5) as executor:
            for i, ((mode, label, group, name, box), path) in enumerate(
                    zip(chosen, executor.map(load_photo, chosen), strict=True), 1):
                with Image.open(path) as stored:
                    RGB = decoded_rgb(stored)
                    views, metrics = make_views(RGB, box, locator, choice, rng)
                result.append(dict(source="Songdo Vision" if mode == "central" else "Songdo Vision truck crops",
                                   group=group, photo=name, track="", camera="bird", label=label,
                                   annotated_area=round(box[2] * box[3], 6), **metrics))
                for name_view, view in views.items():
                    arrays[name_view].append(view)
                if i % 25 == 0 or i == len(chosen):
                    print("Prepared Songdo photos", i, len(chosen), flush=True)
    write(args.out / "photos.csv", result)
    np.savez_compressed(args.out / "inputs.npz", labels=[row["label"] for row in result],
                        **{name: np.stack(data) for name, data in arrays.items()})


if __name__ == "__main__":
    main()
