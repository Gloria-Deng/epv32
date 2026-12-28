#!/usr/bin/env python3
"""Check the train-error candidate on the same eight retained sources as day 6."""
from __future__ import annotations

import sys

import numpy as np

from common import HERE, MODELS, bundle, write_csv

sys.path.insert(0, str(HERE.parents[3] / "tools"))
from train_cifar_quadrants import int8_scores
from train_truck_diverse_retained import as_pixels


def main():
    slices = (("cifar10", 0, 10000), ("cifar101", 10000, 12000), ("cifar102", 12000, 14000),
              ("stl10", 14000, 21200), ("coco", 21200, 21469), ("open_images_test", 21469, 21981),
              ("open_images_validation", 21981, 22365), ("cinic10_imagenet", 22365, 23645))
    with np.load("E:/codexproject/epv32_cifar102_adaptation_20261205/all_sources.npz", allow_pickle=False) as stored:
        all_images, all_labels = stored["images"], stored["labels"]
    rows = []
    for name, start, stop in slices:
        images, labels = all_images[start:stop], all_labels[start:stop]
        pixels = as_pixels(images)
        for model in MODELS:
            scores = int8_scores(pixels, *bundle(model)).astype(np.int16)
            correct = scores.argmax(axis=1) == labels
            rows.append(dict(dataset=name, model=model, total=len(labels), correct=int(correct.sum()),
                             accuracy=float(correct.mean())))
        print(name, {row["model"]: row["correct"] for row in rows if row["dataset"] == name}, flush=True)
    write_csv(HERE / "retained_summary.csv", rows)


if __name__ == "__main__":
    main()
