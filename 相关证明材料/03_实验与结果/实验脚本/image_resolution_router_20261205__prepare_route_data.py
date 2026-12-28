"""Measure candidate crops with the fixed integer image classifier."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_vehicle_locator_20261205"))
from evaluate_locator import load_csv
from eval_cifar_flip import array_batches, image_reference
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, decoded_rgb, frame, preview, selected_view, with_context


MODES = ("ordinary", "224", "288", "352", "416")


def classifier_scores(array, labels, size, reference):
    return np.concatenate([reference(batch) for batch, _ in array_batches(array, labels, None, size)])


def collect(args, name, models, size, reference):
    rows = load_csv(args.sets/name)
    labels = np.asarray([int(row["label"]) for row in rows])
    groups = np.asarray([row["group"] for row in rows])
    photos = np.asarray([row["photo"] for row in rows])
    preview_arrays, choices, time_ms = [], [], []
    for offset, row in enumerate(rows, start=1):
        with Image.open(row["local_photo"]) as source:
            image = decoded_rgb(source)
            ordinary = frame(image, ORDINARY)
            preview_arrays.append(preview(image))
            frames, measured = [ordinary], [0.]
            for locator in models:
                started = perf_counter()
                estimate = locator.locate(image)
                crop = selected_view(estimate, 1.35, .45)
                frames.append(with_context(image, crop, ordinary, 26))
                measured.append((perf_counter()-started)*1000)
        choices.append(frames)
        time_ms.append(measured)
        if offset % 200 == 0 or offset == len(rows):
            print(name, offset, "of", len(rows), flush=True)
    images = np.stack(choices).swapaxes(0, 1).copy()
    scores = np.stack([classifier_scores(crops, labels, size, reference) for crops in images], axis=1)
    np.savez_compressed(args.out/(name.stem+".npz"), images=images, scores=scores,
                        thumbnails=np.stack(preview_arrays), labels=labels, groups=groups, photos=photos,
                        elapsed=np.asarray(time_ms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets",type=Path,required=True)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--classifier",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("manifests",nargs="+",type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    models = [ReferenceLocator(args.models/f"{name}_fp32.onnx", optimized=True, threads=4,
                               allow_spinning=False) for name in MODES[1:]]
    size, reference = image_reference(args.classifier, verify=True)
    for name in args.manifests:
        collect(args, name, models, size, reference)


if __name__ == "__main__":
    main()
