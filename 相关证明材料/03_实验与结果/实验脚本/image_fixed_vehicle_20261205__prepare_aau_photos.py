"""Select AAU RainSnow photographs by intersection and prepare matched vehicle views."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image

from prepare_mio_training import (
    STUDY, ReferenceLocator, decoded_rgb, normalized, save_csv, target, views,
)


SOURCE = "https://www.kaggle.com/api/v1/datasets/download/aalborguniversity/aau-rainsnow/"
DEVELOPMENT = {"Egensevej", "Hjorringvej"}
CLASSES = {3: "car", 8: "single_unit_truck", 6: "bus"}


def release_annotations(path):
    if is_zipfile(path):
        with ZipFile(path) as archive:
            return json.loads(archive.read("aauRainSnow-rgb.json"))
    return json.loads(path.read_bytes())


def main_subjects(source, partition, per_class):
    boxes = defaultdict(list)
    for item in source["annotations"]:
        kind = CLASSES.get(item["category_id"])
        if kind is not None and not item["iscrowd"]:
            x, y, width, height = item["bbox"]
            boxes[item["image_id"]].append((kind, x, y, x + width, y + height))
    candidates = defaultdict(list)
    for item in source["images"]:
        photo = PurePosixPath(item["file_name"])
        intersection, sequence, _ = photo.parts
        if (intersection in DEVELOPMENT) != (partition == "development") or item["id"] not in boxes:
            continue
        match = target(boxes[item["id"]], (item["width"], item["height"]))
        if match:
            kind, area, box = match
            label = 1 if kind == "car" else 9
            frame_number = int(photo.stem.rsplit("-", 1)[-1])
            candidates[intersection, label].append((photo, sequence, frame_number, area, box))

    generator = np.random.default_rng(7906)
    for (intersection, label), group in sorted(candidates.items()):
        taken = defaultdict(list)
        balance = Counter()
        shuffled = generator.permutation(len(group))
        prioritized = []
        for index in shuffled:
            photo, sequence, number, area, box = group[index]
            cell = int(np.searchsorted((.025, .065), area))
            prioritized.append((photo, sequence, number, area, box, cell))
        published = 0
        for cap in ((per_class + 2) // 3, per_class):
            for photo, sequence, number, area, box, cell in prioritized:
                if published >= per_class:
                    break
                if balance[cell] >= cap or any(abs(number - pos) < 24 for pos in taken[sequence]):
                    continue
                balance[cell] += 1
                taken[sequence].append(number)
                published += 1
                yield dict(photo=str(photo), group=intersection, sequence=sequence, label=label,
                           area=area, x0=box[0], y0=box[1], x1=box[2], y1=box[3])


def get_photo(row, root, local_archive):
    photo = PurePosixPath(row["photo"])
    path = root.joinpath(*photo.parts)
    if not path.exists():
        if local_archive is not None:
            with ZipFile(local_archive) as source:
                content = source.read("aaurainsnow/" + str(photo))
        else:
            url = SOURCE + quote(str(photo), safe="") + "?datasetVersionNumber=1"
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=25) as response:
                        content = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
        if content[:4] == b"PK\x03\x04":
            with ZipFile(BytesIO(content)) as source:
                content = source.read(source.namelist()[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", choices=("development", "evaluation"), required=True)
    parser.add_argument("--per-class", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = list(main_subjects(release_annotations(args.annotations), args.partition, args.per_class))
    counts = Counter((row["group"], row["label"]) for row in manifest)
    print("AAU photos", dict(counts), flush=True)
    locator = ReferenceLocator(STUDY / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    data = []
    with ThreadPoolExecutor(max_workers=10) as workers:
        photos = workers.map(lambda row: get_photo(row, args.out / "photos", args.archive), manifest)
        for i, (row, path) in enumerate(zip(manifest, photos, strict=True), start=1):
            with Image.open(path) as stored:
                image = decoded_rgb(stored)
                box = normalized([row[key] for key in ("x0", "y0", "x1", "y1")], image.size)
                rendered, retained = views(image, locator.locate(image), box)
            row.update(auto_coverage=retained, local_photo=path.as_posix())
            data.append(rendered)
            if i % 40 == 0 or i == len(manifest):
                print(args.partition, i, len(manifest), flush=True)
    labels = np.array([row["label"] for row in manifest])
    output = {name: np.stack([item[name] for item in data]) for name in data[0]}
    np.savez_compressed(args.out / (args.partition + ".npz"), labels=labels, **output)
    save_csv(args.out / (args.partition + ".csv"), manifest)


if __name__ == "__main__":
    main()
