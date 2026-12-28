"""Measure how the square crop affects the same held photos with frozen 12×12 weights."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[2] / "tools"))

from collect_nico_contexts import LABELS
from diagnose_cifar_transfer import table
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_cifar_transfer import pixels


def photo_views(path):
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
        w, h = photo.size
        full = np.asarray(photo.resize((32, 32), Image.Resampling.LANCZOS))
        framed = np.asarray(ImageOps.contain(photo, (32, 32), method=Image.Resampling.LANCZOS))
    rows, cols = framed.shape[:2]
    top, left = (32 - rows) // 2, (32 - cols) // 2
    padding = ((top, 32 - rows - top), (left, 32 - cols - left), (0, 0))
    return w, h, full, np.pad(framed, padding, mode="edge")


def evaluate(args):
    with np.load(args.data) as data:
        photos, labels, ids = (data[name] for name in ("images", "labels", "ids"))
    originals = [photo_views(args.originals / identity) for identity in ids]
    variants = {"crop": photos, "resize": np.stack([row[2] for row in originals]),
                "pad": np.stack([row[3] for row in originals])}
    model = read_bundle(args.bundle)
    predicted = {name: int8_scores(pixels(rgb.transpose(0, 3, 1, 2), 12), *model).argmax(1)
                 for name, rgb in variants.items()}
    widths = np.asarray([row[0] for row in originals])
    heights = np.asarray([row[1] for row in originals])
    retained = np.minimum(widths, heights) / np.maximum(widths, heights)
    scoped = []
    for label, target in LABELS.items():
        for key, chosen in (("all", labels == target),
                            ("wide_or_tall", (labels == target) & (retained < 2 / 3))):
            scoped.append(dict(category=label, subset=key, images=int(chosen.sum()),
                               **{name: int((chosen & (result == labels)).sum())
                                  for name, result in predicted.items()}))
    table(args.out / "crop_by_class.csv", scoped)
    table(args.out / "crop_by_photo.csv",
          [dict(photo=identity, label=int(labels[i]), width=int(widths[i]), height=int(heights[i]),
                crop_frame_fraction=round(retained[i], 5),
                **{name: int(result[i]) for name, result in predicted.items()})
           for i, identity in enumerate(ids)])
    for row in scoped:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("originals", "data", "bundle", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    evaluate(args)


if __name__ == "__main__":
    main()
