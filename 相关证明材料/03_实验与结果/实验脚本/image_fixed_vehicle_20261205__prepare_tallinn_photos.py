"""Read annotated Tallinn frames through byte ranges of the original ZIP."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import struct
from urllib.request import Request, urlopen
from xml.etree import ElementTree
import zlib

import numpy as np
from PIL import Image

from prepare_mio_training import (
    STUDY, ReferenceLocator, decoded_rgb, normalized, save_csv, target, views,
)


SOURCE = "https://zenodo.org/records/8301276/files/CIM%20dataset.zip?download=1"
CENTRAL = (4695833626, 4700743198)
LABELS = (4688960762, 4692418307)
DAYS = {"2021-02-25", "2021-03-01", "2021-03-03", "2021-03-08"}
KINDS = {"car": "car", "truck": "single_unit_truck", "van": "work_van", "bus": "bus"}


def section(first, last):
    request = Request(f"{SOURCE}&start={first}", headers={"Range": f"bytes={first}-{last}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                prefix = f"bytes {first}-{last}/"
                if not response.headers.get("Content-Range", "").startswith(prefix):
                    raise OSError(f"ZIP server did not return range {first}-{last}")
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def cached_section(path, range_limits):
    if not path.exists():
        path.write_bytes(section(*range_limits))
    return path.read_bytes()


def catalog(data):
    cursor = 0
    while data[cursor:cursor + 4] == b"PK\x01\x02":
        length = struct.unpack_from("<L", data, cursor + 20)[0]
        name_size, extra_size, comment_size = struct.unpack_from("<HHH", data, cursor + 28)
        offset = struct.unpack_from("<L", data, cursor + 42)[0]
        name_start = cursor + 46
        extra_start = name_start + name_size
        name = PurePosixPath(data[name_start:extra_start].decode("utf8"))
        if offset == 0xffffffff:
            offset = struct.unpack_from("<Q", data, extra_start + 4)[0]
        cursor = extra_start + extra_size + comment_size
        if name.suffix in (".jpg", ".xml"):
            yield name, (offset, length)


def member(data, cursor, length):
    if data[cursor:cursor + 4] != b"PK\x03\x04":
        raise ValueError("ZIP local header is missing")
    method = struct.unpack_from("<H", data, cursor + 8)[0]
    name_size, extra_size = struct.unpack_from("<HH", data, cursor + 26)
    payload = cursor + 30 + name_size + extra_size
    content = data[payload:payload + length]
    return content if method == 0 else zlib.decompress(content, -15)


def choose(catalog_entries, labels, per_class):
    options = defaultdict(list)
    locations = {}
    for name, (offset, length) in catalog_entries:
        stem = name.stem
        day = stem[:10]
        if day not in DAYS:
            continue
        if name.suffix == ".jpg":
            locations[stem] = (offset, length)
            continue
        annotation = ElementTree.fromstring(member(labels, offset - LABELS[0], length))
        boxes = []
        for item in annotation.findall("object"):
            kind = KINDS.get(item.findtext("name"))
            if kind is None:
                continue
            box = tuple(int(item.findtext("bndbox/" + key))
                        for key in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append((kind, *box))
        shape = tuple(int(annotation.findtext("size/" + side)) for side in ("width", "height"))
        match = target(boxes, shape) if boxes else None
        if match:
            kind, area, box = match
            label = 1 if kind == "car" else 9
            sequence, frame = stem.rsplit("_frame_", 1)
            options[day, label].append((stem, sequence, int(frame), area, box))

    rng = np.random.default_rng(8005)
    for (day, label), choices in sorted(options.items()):
        taken_frames = defaultdict(list)
        count = 0
        for i in rng.permutation(len(choices)):
            stem, sequence, frame_number, area, box = choices[i]
            if any(abs(frame_number - earlier) < 60 for earlier in taken_frames[sequence]):
                continue
            taken_frames[sequence].append(frame_number)
            count += 1
            yield dict(photo=stem + ".jpg", group=day, sequence=sequence, label=label, area=area,
                       x0=box[0], y0=box[1], x1=box[2], y1=box[3]), locations[stem]
            if count == per_class:
                break


def download(args, spec):
    row, (offset, length) = spec
    path = args.out / "photos" / row["photo"]
    if not path.exists():
        data = section(offset, offset + length + 399)
        path.write_bytes(member(data, 0, length))
    return row, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=12)
    args = parser.parse_args()
    (args.out / "photos").mkdir(parents=True, exist_ok=True)
    central = cached_section(args.out / "catalog.bin", CENTRAL)
    labels = cached_section(args.out / "labels.bin", LABELS)
    sample = list(choose(catalog(central), labels, args.per_class))
    print("Tallinn photos", dict(Counter((row["group"], row["label"]) for row, _ in sample)),
          flush=True)
    locator = ReferenceLocator(STUDY / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    data, order = [], []
    with ThreadPoolExecutor(max_workers=8) as workers:
        for i, (row, path) in enumerate(workers.map(lambda spec: download(args, spec), sample), start=1):
            with Image.open(path) as image:
                photo = decoded_rgb(image)
                box = normalized([row[key] for key in ("x0", "y0", "x1", "y1")], photo.size)
                prepared, retained = views(photo, locator.locate(photo), box)
            row.update(auto_coverage=retained, local_photo=path.as_posix())
            data.append(prepared)
            order.append(row)
            if i % 24 == 0 or i == len(sample):
                print("Tallinn photos prepared", i, len(sample), flush=True)
    np.savez_compressed(args.out / "evaluation.npz", labels=[row["label"] for row in order],
                        **{name: np.stack([item[name] for item in data]) for name in data[0]})
    save_csv(args.out / "evaluation.csv", order)


if __name__ == "__main__":
    main()
