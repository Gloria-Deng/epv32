"""Prepare matched KITTI road photos for an external vehicle classification evaluation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import struct
import sys
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from diagnose_cifar_transfer import table
from prepare_cifar_coco import center_on_object, intersects
from prepare_cifar_shift import matches_source, normalize, small_rgb


SOURCE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"
CLASSES = {"Car": 1, "Truck": 9}
NEARBY = (*CLASSES, "Van", "Tram", "Misc")
RESIZE = Image.Resampling.LANCZOS
SMALL_AREA = .15


def get_range(url, start, stop):
    for attempt in range(3):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{stop-1}"},
                              timeout=25, stream=True) as response:
                response.raise_for_status()
                span = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not span.startswith(f"bytes {start}-{stop-1}/"):
                    raise OSError(f"Unexpected archive byte range: {span}")
                return response.content, int(span.split("/")[1])
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise


class ArchiveIndex:
    def __init__(self, url):
        self.url = url
        _, self.size = get_range(url, 0, 1)
        self.position = 0

    def seek(self, offset, origin=0):
        self.position = (0, self.position, self.size)[origin] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        start = self.position
        end = min(self.size, start+count) if count >= 0 else self.size
        if end <= start:
            return b""
        data, _ = get_range(self.url, start, end)
        self.position = end
        return data


def download_image(info):
    start = info.header_offset
    data, _ = get_range(SOURCE, start, start+info.compress_size+256)
    signature, *_, name_length, extra_length = struct.unpack_from("<4s5H3I2H", data)
    if signature != b"PK\x03\x04":
        raise ValueError(info.filename)
    index = 30+name_length+extra_length
    compressed = data[index:index+info.compress_size]
    payload = zlib.decompress(compressed, -15) if info.compress_type == ZIP_DEFLATED else compressed
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"Invalid PNG archive member: {info.filename}")
    return payload


def read_objects(archive, filename):
    objects = []
    for line in archive.read(filename).decode("ascii").splitlines():
        name, truncated, occluded, _, left, top, right, bottom, *_ = line.split()
        if name in NEARBY:
            x, y, x1, y1 = map(float, (left, top, right, bottom))
            objects.append((name, (x, y, x1-x, y1-y), float(truncated), int(occluded)))
    return objects


def dominant(objects, width, height):
    side = min(width, height)
    left, top = (width-side)/2, (height-side)/2
    crop = (left, top, left+side, top+side)
    ranked = sorted(((intersects(obj[1], crop), obj) for obj in objects), reverse=True)
    area, (name, box, truncated, occluded) = ranked[0]
    if name not in CLASSES or truncated > .3 or occluded > 1 or box[3] < 25:
        return None
    if area < max(.016 * side**2, .85 * box[2] * box[3]):
        return None
    if any(other[0] != name and visible > .30 * area for visible, other in ranked[1:]):
        return None
    return name, area/side**2, box, crop


def read_views(item):
    identity, objects, info = item
    with Image.open(BytesIO(download_image(info))) as image:
        photo = image.convert("RGB")
    target = dominant(objects, *photo.size)
    if target is None:
        return None
    label, coverage, box, crop = target
    full = ImageOps.fit(photo, (32, 32), method=RESIZE)
    closeup = photo.crop(center_on_object(box, *photo.size)).resize((32, 32), RESIZE)
    x, y, width, height = box
    side = crop[2]-crop[0]
    x0 = max(0, int(np.floor(32*(x-crop[0])/side)))
    y0 = max(0, int(np.floor(32*(y-crop[1])/side)))
    x1 = min(32, int(np.ceil(32*(x+width-crop[0])/side)))
    y1 = min(32, int(np.ceil(32*(y+height-crop[1])/side)))
    low_detail = full.filter(ImageFilter.GaussianBlur(3))
    rect = (x0, y0, x1, y1)
    low_detail.paste(full.crop(rect), rect)
    return identity, label, coverage, tuple(np.asarray(view) for view in (full, closeup, low_detail))


def prepare(args):
    candidates = {}
    with ZipFile(ArchiveIndex(SOURCE)) as remote:
        for info in remote.infolist():
            if info.filename.startswith("training/image_2/") and info.filename.endswith(".png"):
                candidates[Path(info.filename).stem] = info
    pools = {(label, small): [] for label in CLASSES for small in (True, False)}
    with ZipFile(args.labels) as archive:
        for filename in sorted(archive.namelist()):
            if not filename.endswith(".txt") or not filename.startswith("training/label_2/"):
                continue
            identity = Path(filename).stem
            objects = read_objects(archive, filename)
            if not objects:
                continue
            target = dominant(objects, 1242, 375)
            if target is not None:
                label, area, *_ = target
                pools[label, area <= SMALL_AREA].append((identity, objects, candidates[identity]))
    rng = np.random.default_rng(20261268)
    rows, views, thumbnails = [], [], []
    counts = Counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for (label, small), items in pools.items():
            print(label, "small" if small else "large", len(items), "eligible before decoding", flush=True)
            order = rng.permutation(len(items))
            for index in range(0, len(items), 20):
                if counts[label, small] >= args.count:
                    break
                batch = [items[i] for i in order[index:index+20]]
                for result in pool.map(read_views, batch):
                    if result is None or counts[label, small] >= args.count:
                        continue
                    identity, name, area, pictures = result
                    if name != label or (area <= SMALL_AREA) != small:
                        continue
                    sample = small_rgb(pictures[0][None])
                    if thumbnails:
                        previous = np.concatenate(thumbnails)
                        if matches_source(sample, normalize(previous), normalize(previous[:, :, ::-1]))[0]:
                            continue
                    thumbnails.append(sample)
                    counts[label, small] += 1
                    views.append(pictures)
                    rows.append(dict(photo_id=identity, category=label, label=CLASSES[label],
                                     group="small" if small else "large", area=round(area, 6)))
            print(label, "small" if small else "large", counts[label, small], "accepted", flush=True)
    stack = np.asarray(views)
    for index, name in enumerate(("full", "box", "blur")):
        np.savez_compressed(args.out/f"kitti_{name}.npz", images=stack[:, index],
                            labels=np.asarray([row["label"] for row in rows]),
                            groups=np.asarray([row["group"] for row in rows]))
    table(args.out/"kitti_photos.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=80)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)
    prepare(arguments)
