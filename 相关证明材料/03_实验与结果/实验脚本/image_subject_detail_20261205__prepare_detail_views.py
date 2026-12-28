"""Compare vehicle views after a single locator pass, retaining original photo geometry."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

LOCATOR = Path(__file__).resolve().parents[1] / "image_vehicle_locator_20261205"
sys.path.insert(0, str(LOCATOR))
from subject_detail import crop_extent, detail
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, blend_context, coverage, decoded_rgb, frame, selected_view, with_context


OPTIONS = {
    "square_zoom": (1.18, .08, False),
    "square_room": (1.40, .10, False),
    "rect_zoom": (1.18, .08, True),
    "rect_room": (1.40, .10, True),
}
CAMERA_COLUMNS = ("x0", "y0", "x1", "y1")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def marked_box(row, photo):
    if not all(name in row for name in CAMERA_COLUMNS):
        return None
    x0, y0, x1, y1 = (float(row[name]) for name in CAMERA_COLUMNS)
    width, height = photo.size
    side = min(width, height)
    x = (x0 + x1 - width + side) / (2 * side)
    y = (y0 + y1 - height + side) / (2 * side)
    return x, y, (x1 - x0) / side, (y1 - y0) / side, 1.


def add_marked(photo, target, ordinary, options):
    view, size = crop_extent(target, *OPTIONS["rect_zoom"])
    subject = frame(photo, view, size)
    # Downsample the selected region before enlarging it, preserving the same extent and scene.
    low_width = max(1, round(size[0] * 6 / max(size)))
    low_height = max(1, round(size[1] * 6 / max(size)))
    compact = Image.fromarray(subject).resize((low_width, low_height), Image.Resampling.BOX)
    smooth = np.asarray(compact.resize(size, Image.Resampling.BILINEAR))
    options["marked_native"] = blend_context(ordinary, subject)
    options["marked_six_pixels"] = blend_context(ordinary, smooth)


def render(photo, box, target, modes):
    x, y, width, height, confidence = box
    ordinary = frame(photo, ORDINARY)
    old = selected_view((x, y, max(width, height), confidence), 1.35, .45)
    options = {"context": with_context(photo, old, ordinary, 26)}
    if "tight" in modes:
        options["tight"] = with_context(photo, old, ordinary, 32)
    for name, recipe in OPTIONS.items():
        if name in modes:
            options[name] = detail(photo, box, *recipe)
    if "marked_native" in modes:
        add_marked(photo, target, ordinary, options)
    geometry = dict(detector_confidence=confidence, detected_width=width, detected_height=height,
                    original_short_side="", original_long_side="", marked_in_context="")
    if target:
        tx, ty, tw, th, _ = target
        span = min(photo.size)
        actual = (tx - tw / 2, ty - th / 2, tw, th)
        geometry.update(original_short_side=min(tw, th) * span, original_long_side=max(tw, th) * span,
                        marked_in_context=coverage(actual, old))
    return options, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--marked", action="store_true")
    parser.add_argument("--only", nargs="+", choices=("tight", *OPTIONS))
    parser.add_argument("sources", nargs="+", metavar="NAME=MANIFEST")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    modes = ["context", *(args.only or ("tight", *OPTIONS))]
    if args.marked:
        modes += ["marked_native", "marked_six_pixels"]
    data = {name: [] for name in modes}
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    records = []
    for source in args.sources:
        cohort, manifest = source.split("=", 1)
        rows = read(manifest)
        for i, row in enumerate(rows, start=1):
            with Image.open(row["local_photo"]) as stored:
                photo = decoded_rgb(stored)
                target = marked_box(row, photo)
                views, geometry = render(photo, locator.locate_box(photo), target, modes)
            records.append(dict(source=cohort, group=row["group"], photo=row["photo"],
                                label=int(row["label"]), **geometry))
            for mode in modes:
                data[mode].append(views[mode])
            if i % 60 == 0 or i == len(rows):
                print(cohort, i, len(rows), flush=True)
    np.savez_compressed(args.out / "views.npz", labels=[row["label"] for row in records],
                        **{name: np.stack(pictures) for name, pictures in data.items()})
    write(args.out / "photos.csv", records)


if __name__ == "__main__":
    main()
