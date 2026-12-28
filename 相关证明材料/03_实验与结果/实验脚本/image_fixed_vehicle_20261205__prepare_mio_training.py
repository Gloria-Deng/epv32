"""Build vehicle training views from MIO-TCD, excluding the earlier diagnostic photos."""

import argparse
from collections import Counter
import csv
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image


CCTV = Path(__file__).resolve().parents[1] / "image_resolution_router_20261205"
sys.path.insert(0, str(CCTV))
from prepare_fixed_camera import KINDS, LIMITS, annotations, remove_similar, save_csv, target
from diagnose_fixed_camera import (
    ORDINARY, STUDY, ReferenceLocator, coverage, decoded_rgb, frame, normalized,
    selected_view, square, with_context,
)


def views(photo, estimate, box):
    ordinary = frame(photo, ORDINARY)
    detected = selected_view(estimate, 1.35, .45)
    x, y, width, height = box
    manual = square((x + width / 2, y + height / 2, max(width, height), 1.), 1.35)
    return {
        "ordinary": ordinary,
        "automatic": with_context(photo, detected, ordinary, 26),
        "annotated": with_context(photo, manual, ordinary, 26),
    }, coverage(box, detected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-area", type=int, default=180)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.prior.open(encoding="utf8", newline="") as stream:
        previous = {Path(row["photo"]).stem for row in csv.DictReader(stream)}
    rng = np.random.default_rng(20261257)
    collected, records = [], []
    counts = Counter()
    locator = ReferenceLocator(STUDY / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    with tarfile.open(args.archive, "r:") as archive:
        labeled = annotations(archive)
        files = {Path(member.name).stem: member for member in archive.getmembers()
                 if "/train/" in member.name and member.name.endswith(".jpg")}
        for label in (9, 1):
            selected = []
            names = sorted(name for name, objects in labeled.items()
                           if name in files and name not in previous
                           and any(KINDS.get(obj[0]) == label for obj in objects))
            for index in rng.permutation(len(names)):
                name = names[index]
                with archive.extractfile(files[name]) as stream:
                    payload = stream.read()
                with Image.open(BytesIO(payload)) as source:
                    photo = decoded_rgb(source)
                    match = target(labeled[name], photo.size)
                    if match is None or KINDS[match[0]] != label:
                        continue
                    kind, area, box = match
                    cell = int(np.searchsorted(LIMITS, area))
                    if counts[label, cell] >= args.per_area:
                        continue
                    scene = frame(photo, ORDINARY)
                    subject = np.asarray(photo.crop(box).resize((32, 32), Image.Resampling.LANCZOS))
                    if remove_similar((scene, subject), selected):
                        continue
                    pictures, cover = views(photo, locator.locate(photo), normalized(box, photo.size))
                collected.append(pictures)
                records.append(dict(photo=name + ".jpg", label=label, original_label=kind, area=area,
                                    stratum=cell, auto_coverage=cover))
                counts[label, cell] += 1
                if sum(counts[label, level] for level in range(3)) >= 3 * args.per_area:
                    break
            print("MIO photos by area", label, [counts[label, n] for n in range(3)], flush=True)
    labels = np.array([row["label"] for row in records])
    np.savez_compressed(args.out / "training.npz", labels=labels,
                        **{name: np.stack([item[name] for item in collected]) for name in collected[0]})
    save_csv(args.out / "training.csv", records)


if __name__ == "__main__":
    main()
