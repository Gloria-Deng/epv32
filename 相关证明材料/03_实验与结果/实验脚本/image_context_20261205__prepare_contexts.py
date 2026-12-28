"""Prepare fixed NICO++ background splits for full ten-class inference."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from collect_nico_contexts import LABELS
from cifar_pixels import area_pixels, quantized_pixels
from diagnose_cifar_transfer import raw_images, table
from prepare_cifar_shift import matches_source, normalize, small_rgb
from eval_cifar_board import image_features

TRAIN_CONTEXTS = ("dim", "grass")


def load_photos(directory, splits):
    images, rows = [], []
    for split, domains in splits.items():
        for domain in domains:
            for label, index in LABELS.items():
                local = directory / domain / label
                paths = sorted(path for path in local.glob("*") if path.is_file())
                if not paths:
                    raise ValueError(f"No original photos found for {domain} / {label}")
                for path in paths:
                    try:
                        with Image.open(path) as photo:
                            rgb = ImageOps.fit(ImageOps.exif_transpose(photo).convert("RGB"), (32, 32),
                                               method=Image.Resampling.LANCZOS)
                        image = np.asarray(rgb)
                    except (UnidentifiedImageError, OSError):
                        print("Unreadable", path.relative_to(directory), flush=True)
                        continue
                    images.append(image)
                    rows.append(dict(split=split, context=domain, category=label, label=index,
                                     photo=path.relative_to(directory).as_posix()))
    return np.stack(images), rows


def filter_duplicates(images, other_sets):
    samples = small_rgb(images)
    candidates = normalize(samples)
    mirrored = normalize(samples[:, :, ::-1])
    previous = []
    for path in other_sets:
        raw, _ = raw_images(path)
        previous.append(small_rgb(raw.transpose(0, 2, 3, 1)))
    pool = np.concatenate(previous)
    original = normalize(pool)
    reverse = normalize(pool[:, :, ::-1])
    with threadpool_limits(4):
        duplicates = matches_source(samples, original, reverse)
        seen = np.arange(len(candidates))
        for start in range(0, len(candidates), 64):
            stop = min(start + 64, len(candidates))
            left = candidates[start:stop]
            similarity = np.maximum(left @ candidates.T, left @ mirrored.T)
            duplicates[start:stop] |= ((similarity >= .995) & (seen < seen[start:stop, None])).any(axis=1)
    return duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--test-contexts", nargs="+", default=("outdoor",))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    contexts = TRAIN_CONTEXTS if args.split == "train" else args.test_contexts
    images, rows = load_photos(args.originals, {args.split: contexts})
    duplicates = filter_duplicates(images, args.against)
    for row, duplicate in zip(rows, duplicates, strict=True):
        row["used"] = int(not duplicate)
    if args.split == "train":
        generator = np.random.default_rng(20261205)
        for domain in contexts:
            for label in LABELS:
                ids = [i for i, row in enumerate(rows) if row["used"] and row["context"] == domain
                       and row["category"] == label]
                for i in generator.permutation(ids)[:len(ids)//5]:
                    rows[i]["split"] = "development"
    table(args.out / f"{args.split}_partitions.csv", rows)
    outputs = ("train", "development") if args.split == "train" else ("test",)
    for split in outputs:
        indices = [i for i, row in enumerate(rows) if row["split"] == split and row["used"]]
        photos = [rows[i] for i in indices]
        context = np.asarray([row["context"] for row in photos])
        labels = np.asarray([row["label"] for row in photos])
        local = images[indices]
        for domain in contexts:
            for label, index in LABELS.items():
                positions = np.flatnonzero((context == domain) & (labels == index))
                if not len(positions):
                    raise ValueError(f"No retained photos for {domain} / {label}")
                print(split, domain, label, len(positions), flush=True)
        if split == "test":
            converted = quantized_pixels(area_pixels(local.transpose(0, 3, 1, 2), 12)).transpose(0, 2, 3, 1)
            for row, batch_input in zip(photos, converted, strict=True):
                expected = image_features(args.originals / row["photo"], size=12)
                np.testing.assert_array_equal(expected, batch_input)
            print(len(photos), "original photos,", converted.size, "normal input bytes matched", flush=True)
        np.savez_compressed(args.out / f"{split}.npz", images=local, labels=labels, context=context,
                            ids=np.asarray([row["photo"] for row in photos]))
    print("Previously used photos or near copies excluded", int(duplicates.sum()), flush=True)


if __name__ == "__main__":
    main()
