#!/usr/bin/env python3
"""Compare base, ordinary, and teacher INT8 candidates on night and eight retained sources."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_truck_diverse_retained import as_pixels

BASE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
NIGHT = Path("E:/codexproject/epv32_12x12_night_20261207")
DAY5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day5_crop_aspect"
ALL_SOURCES = Path("E:/codexproject/epv32_cifar102_adaptation_20261205/all_sources.npz")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MODELS = ("base", "ordinary", "teacher")


def load_images(path, key="images"):
    with np.load(path, allow_pickle=False) as stored:
        return stored[key].copy(), stored["labels"].copy(), stored["ids"].copy() if "ids" in stored.files else np.arange(len(stored["labels"]))


def datasets():
    items = []
    images, labels, ids = load_images(DAY5 / "corrected_pixel_training_1p24_views.npz", key="rgb")
    night = np.asarray([int(str(item)[1:]) >= 109 for item in ids])
    items.append(("night_all", images[night], labels[night], ids[night]))
    items.append(("mio_holdout", images[~night], labels[~night], ids[~night]))
    items.append(("road333_all", images, labels, ids))
    for source in ("mio", "traffic"):
        images, labels, ids = load_images(NIGHT / f"{source}_dev.npz")
        items.append((f"{source}_dev", images, labels, ids))
    with np.load(ALL_SOURCES, allow_pickle=False) as stored:
        all_images, all_labels = stored["images"], stored["labels"]
    slices = (
        ("cifar10", 0, 10000), ("cifar101", 10000, 12000), ("cifar102", 12000, 14000),
        ("stl10", 14000, 21200), ("coco", 21200, 21469), ("open_images_test", 21469, 21981),
        ("open_images_validation", 21981, 22365), ("cinic10_imagenet", 22365, 23645))
    for name, start, stop in slices:
        items.append((name, all_images[start:stop], all_labels[start:stop], np.arange(start, stop)))
    return items


def main():
    bundles = {"base": read_bundle(BASE), "ordinary": read_bundle(HERE / "ordinary"), "teacher": read_bundle(HERE / "teacher")}
    summary_rows, class_rows = [], []
    saved = {}
    for name, images, labels, ids in datasets():
        pixels = as_pixels(images)
        results = {}
        for model in MODELS:
            scores = int8_scores(pixels, *bundles[model]).astype(np.int16)
            predictions = scores.argmax(axis=1)
            results[model] = scores, predictions
            saved[f"{name}_{model}_scores"] = scores
            saved[f"{name}_{model}_predictions"] = predictions
        saved[f"{name}_labels"] = labels
        saved[f"{name}_ids"] = ids.astype(np.str_)
        base_pred = results["base"][1]
        for model in MODELS:
            pred = results[model][1]
            correct = pred == labels
            base_correct = base_pred == labels
            row = dict(dataset=name, model=model, total=len(labels), correct=int(correct.sum()),
                       accuracy=float(correct.mean()), car_total=int(np.sum(labels == 1)),
                       car_correct=int(np.sum((labels == 1) & correct)), truck_total=int(np.sum(labels == 9)),
                       truck_correct=int(np.sum((labels == 9) & correct)), cat_total=int(np.sum(labels == 3)),
                       cat_correct=int(np.sum((labels == 3) & correct)), dog_total=int(np.sum(labels == 5)),
                       dog_correct=int(np.sum((labels == 5) & correct)),
                       corrected_vs_base=int(np.sum(correct & ~base_correct)),
                       regressed_vs_base=int(np.sum(base_correct & ~correct)))
            summary_rows.append(row)
            for label, class_name in enumerate(CLASSES):
                subset = labels == label
                if np.any(subset):
                    class_rows.append(dict(dataset=name, model=model, label=label, class_name=class_name,
                                           total=int(subset.sum()), correct=int(np.sum(correct & subset))))
        print(name, {model: int(np.sum(results[model][1] == labels)) for model in MODELS}, flush=True)
    np.savez_compressed(HERE / "integer_results.npz", **saved)
    for path, rows in ((HERE / "integer_summary.csv", summary_rows), (HERE / "integer_by_class.csv", class_rows)):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    selection = {}
    for model in ("ordinary", "teacher"):
        rows = [row for row in summary_rows if row["model"] == model]
        selection[model] = {row["dataset"]: row["correct"] for row in rows}
    (HERE / "integer_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
