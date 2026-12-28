"""Measure view and local-detail effects on the project's existing KITTI photo set."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_vod import LOCATOR, ReferenceLocator, annotated_box, decoded_rgb, detail, views, write


MARGIN = Path(__file__).resolve().parents[1] / "image_vehicle_margin_20261205"
sys.path.insert(0, str(MARGIN))
from prepare_kitti_vehicles import ArchiveIndex, SOURCE, dominant, download_image, read_objects


def load_photo(member, root):
    path = root / Path(member.filename).name
    if not path.exists():
        path.write_bytes(download_image(member))
    with Image.open(BytesIO(path.read_bytes())) as source:
        return decoded_rgb(source)


def labeled_direction(annotations, category, box):
    for line in annotations.splitlines():
        values = line.split()
        if values[0] == category and tuple(map(float, values[4:6])) == box[:2]:
            alpha = float(values[3])
            sine = np.sin(alpha)
            direction = "front" if sine > .7071 else "back" if sine < -.7071 else "side"
            return direction, alpha
    raise ValueError(f"Missing KITTI direction for {category} {box}")


def blur_band(image, box, at_bottom):
    left, top, right, bottom = map(round, box)
    band = max(1, round((bottom - top) / 3))
    y0 = bottom - band if at_bottom else top
    rect = (left, y0, right, y0 + band)
    patch = image.crop(rect)
    low = patch.resize((2, 2), Image.Resampling.BOX).resize(patch.size, Image.Resampling.BILINEAR)
    result = image.copy()
    result.paste(low, rect[:2])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=MARGIN / "road_per_photo.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    with args.previous.open(encoding="utf8", newline="") as stream:
        prior = list(csv.DictReader(stream))
    with ZipFile(ArchiveIndex(SOURCE)) as remote:
        source_info = {Path(x.filename).stem: x for x in remote.infolist()
                       if x.filename.startswith("training/image_2/") and x.filename.endswith(".png")}
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    output, records = defaultdict(list), []
    with ZipFile(args.labels) as archive, ThreadPoolExecutor(max_workers=10) as workers:
        order = [source_info[photo["photo_id"]] for photo in prior]
        for row, image in zip(prior, workers.map(lambda member: load_photo(member, photos), order), strict=True):
            identity = row["photo_id"]
            label_path = f"training/label_2/{identity}.txt"
            match = dominant(read_objects(archive, label_path), *image.size)
            if not match:
                raise ValueError(f"The original KITTI criterion no longer accepts {identity}")
            category, area, box, _ = match
            if category != row["category"]:
                raise ValueError(f"Different subject in KITTI picture {identity}")
            direction, alpha = labeled_direction(archive.read(label_path).decode("ascii"), category, box)
            x, y, width, height = box
            coords = (x, y, x + width, y + height)
            rendered = views(image, coords, locator)
            for name, picture in rendered.items():
                output[name].append(picture)
            ideal = annotated_box(coords, image.size)
            output["top_band_soft"].append(detail(blur_band(image, coords, False), ideal))
            output["bottom_band_soft"].append(detail(blur_band(image, coords, True), ideal))
            records.append(dict(photo=identity + ".png", group=row["drive"], label=row["label"],
                                direction=direction, alpha=alpha, area=area))
            if len(records) % 60 == 0:
                print("KITTI annotated frames", len(records), flush=True)
    print("KITTI direction and type", dict(Counter((x["direction"], x["label"]) for x in records)),
          flush=True)
    write(args.out / "evaluation.csv", records)
    np.savez_compressed(args.out / "evaluation.npz", labels=[int(x["label"]) for x in records],
                        **{name: np.stack(pictures) for name, pictures in output.items()})


if __name__ == "__main__":
    main()
