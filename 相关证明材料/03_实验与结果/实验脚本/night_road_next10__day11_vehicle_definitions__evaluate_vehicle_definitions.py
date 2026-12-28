#!/usr/bin/env python3
"""Evaluate both definitions with the existing INT8 scoring code and retained sources."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY1 = ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split"
DAY5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day5_crop_aspect"
ROAD333 = ROOT / "03_实验与结果/results/bench/road333_attribution"
sys.path.insert(0, str(ROOT / "tools"))
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_truck_diverse_retained import as_pixels

BASE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
WORK = Path("E:/codexproject/epv32_day11_vehicle_definitions")
ALL_SOURCES = Path("E:/codexproject/epv32_cifar102_adaptation_20261205/all_sources.npz")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MODELS = ("base", "broad", "explicit")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_road(path):
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in stored.files}


def road_dataset(arm, split):
    items = []
    for source in ("mio", "traffic"):
        data = load_road(WORK / f"{arm}_{source}_{split}.npz")
        metadata = [dict(sample_id=str(sample_id), source=source, split=split,
                         photo=str(photo), image_path=str(image_path), source_class=str(source_class),
                         original_class_name=str(class_name), object_number=str(sample_id).rsplit("_A", 1)[-1],
                         registered_target_id=str(target)) for sample_id, photo, image_path, source_class, class_name, target in zip(
                             data["ids"], data["photos"], data["image_paths"], data["source_classes"], data["class_names"],
                             data["registered_target_ids"], strict=True)]
        items.append((f"{source}_{split}_{arm}_scope", data["images"], data["labels"], metadata))
    return items


def holdout_dataset():
    with np.load(DAY5 / "corrected_pixel_training_1p24_views.npz", allow_pickle=False) as stored:
        images, labels, ids = stored["rgb"].copy(), stored["labels"].copy(), stored["ids"].copy()
    index = {row["road_target_id"]: row for row in read_csv(ROAD333 / "road333_index.csv")}
    annotations = {row["registered_target_id"]: row for row in read_csv(DAY1 / "annotations.csv") if row["registered_target_id"]}
    annotations_by_id = {row["annotation_id"]: row for row in read_csv(DAY1 / "annotations.csv")}
    targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    frames = {row["frame_id"]: row for row in read_csv(DAY1 / "frames.csv")}
    metadata = []
    for sample_id, label in zip(ids, labels, strict=True):
        row = index[str(sample_id)]
        target = targets[str(sample_id)]
        annotation = annotations_by_id[target["matched_json_annotation_ids"]] if target["matched_json_annotation_ids"] else annotations[str(sample_id)]
        metadata.append(dict(sample_id=str(sample_id), source=row["source"], split="holdout", photo=row["photo"],
                             image_path=frames[annotation["frame_id"]]["image_path"], source_class=annotation["source_class"],
                             original_class_name=annotation["class_name"], object_number=annotation["annotation_id"].rsplit("_A", 1)[-1],
                             registered_target_id=str(sample_id)))
    return [("road333_holdout", images, labels, metadata)]


def datasets():
    items = road_dataset("explicit", "dev") + road_dataset("broad", "dev") + holdout_dataset()
    explicit_dev = [(name, images, labels, metadata) for name, images, labels, metadata in items if name.endswith("dev_explicit_scope")]
    items.append(("road_dev_explicit", np.concatenate([item[1] for item in explicit_dev]),
                  np.concatenate([item[2] for item in explicit_dev]),
                  [row for item in explicit_dev for row in item[3]]))
    broad_dev = [(name, images, labels, metadata) for name, images, labels, metadata in items if name.endswith("dev_broad_scope")]
    items.append(("road_dev_broad_scope", np.concatenate([item[1] for item in broad_dev]),
                  np.concatenate([item[2] for item in broad_dev]),
                  [row for item in broad_dev for row in item[3]]))
    with np.load(ALL_SOURCES, allow_pickle=False) as stored:
        all_images, all_labels = stored["images"], stored["labels"]
    slices = (
        ("cifar10", 0, 10000), ("cifar101", 10000, 12000), ("cifar102", 12000, 14000),
        ("stl10", 14000, 21200), ("coco", 21200, 21469), ("open_images_test", 21469, 21981),
        ("open_images_validation", 21981, 22365), ("cinic10_imagenet", 22365, 23645))
    for name, start, stop in slices:
        metadata = [dict(sample_id=str(i), source=name, split="retained", photo="", image_path="",
                         source_class="", original_class_name="", object_number="", registered_target_id="")
                    for i in range(start, stop)]
        items.append((name, all_images[start:stop], all_labels[start:stop], metadata))
    return items


def main():
    bundles = {"base": read_bundle(BASE), "broad": read_bundle(HERE / "models/broad"),
               "explicit": read_bundle(HERE / "models/explicit")}
    summary_rows, class_rows, raw_rows, result_rows, comparison_rows = [], [], [], [], []
    saved = {}
    for name, images, labels, metadata in datasets():
        pixels = as_pixels(images)
        results = {}
        for model in MODELS:
            scores = int8_scores(pixels, *bundles[model]).astype(np.int16)
            predictions = scores.argmax(axis=1)
            results[model] = scores, predictions
            saved[f"{name}_{model}_scores"] = scores
            saved[f"{name}_{model}_predictions"] = predictions
        saved[f"{name}_labels"] = labels
        saved[f"{name}_ids"] = np.asarray([row["sample_id"] for row in metadata], dtype=np.str_)
        base_pred = results["base"][1]
        base_correct = base_pred == labels
        for model in MODELS:
            scores, pred = results[model]
            correct = pred == labels
            row = dict(dataset=name, model=model, total=len(labels), correct=int(correct.sum()),
                       accuracy=float(correct.mean()), car_total=int(np.sum(labels == 1)),
                       car_correct=int(np.sum((labels == 1) & correct)), truck_total=int(np.sum(labels == 9)),
                       truck_correct=int(np.sum((labels == 9) & correct)),
                       fixed_vs_base=int(np.sum(correct & ~base_correct)),
                       regressed_vs_base=int(np.sum(base_correct & ~correct)),
                       car_to_truck=int(np.sum((labels == 1) & (pred == 9))),
                       truck_to_car=int(np.sum((labels == 9) & (pred == 1))),
                       predicted_other_class=int(np.sum((pred != 1) & (pred != 9))))
            summary_rows.append(row)
            for label, class_name in enumerate(CLASSES):
                subset = labels == label
                if np.any(subset):
                    class_rows.append(dict(dataset=name, model=model, label=label, class_name=class_name,
                                           total=int(subset.sum()), correct=int(np.sum(correct & subset))))
            raw_classes = sorted({row["source_class"] for row in metadata if row["source_class"]})
            for raw_class in raw_classes:
                subset = np.asarray([row["source_class"] == raw_class for row in metadata])
                raw_rows.append(dict(dataset=name, model=model, source_class=raw_class,
                                     total=int(subset.sum()), correct=int(np.sum(correct & subset)),
                                     fixed_vs_base=int(np.sum(subset & correct & ~base_correct)),
                                     regressed_vs_base=int(np.sum(subset & base_correct & ~correct))))
            for i, meta in enumerate(metadata):
                item = dict(dataset=name, model=model, **meta, label=int(labels[i]), prediction=int(pred[i]),
                            predicted_class=CLASSES[int(pred[i])], correct=int(correct[i]),
                            base_prediction=int(base_pred[i]), fixed_vs_base=int(correct[i] and not base_correct[i]),
                            regressed_vs_base=int(base_correct[i] and not correct[i]))
                item.update({f"score_{class_name}": int(scores[i, j]) for j, class_name in enumerate(CLASSES)})
                result_rows.append(item)
        by_model = {row["model"]: row for row in summary_rows if row["dataset"] == name}
        for category in ("all", "car", "truck"):
            broad_correct = by_model["broad"][f"{category}_correct" if category != "all" else "correct"]
            explicit_correct = by_model["explicit"][f"{category}_correct" if category != "all" else "correct"]
            broad_pred, explicit_pred = results["broad"][1], results["explicit"][1]
            subset = np.ones(len(labels), dtype=bool) if category == "all" else labels == (1 if category == "car" else 9)
            comparison_rows.append(dict(dataset=name, category=category, total=int(subset.sum()),
                                        broad_correct=broad_correct, explicit_correct=explicit_correct,
                                        delta_explicit_minus_broad=explicit_correct - broad_correct,
                                        explicit_only_correct=int(np.sum(subset & (explicit_pred == labels) & (broad_pred != labels))),
                                        broad_only_correct=int(np.sum(subset & (broad_pred == labels) & (explicit_pred != labels)))))
        print(name, {model: int(np.sum(results[model][1] == labels)) for model in MODELS}, flush=True)
    np.savez_compressed(HERE / "integer_scores.npz", **saved)
    write_csv(HERE / "evaluation_summary.csv", summary_rows)
    write_csv(HERE / "evaluation_by_class.csv", class_rows)
    write_csv(HERE / "evaluation_by_raw_class.csv", raw_rows)
    write_csv(HERE / "definition_comparison.csv", comparison_rows)
    write_csv(HERE / "per_sample_results.csv", result_rows)
    checks = {}
    base333 = next(row for row in summary_rows if row["dataset"] == "road333_holdout" and row["model"] == "base")
    checks["base_road333_correct_34"] = base333["correct"] == 34
    night = [row for row in result_rows if row["dataset"] == "road333_holdout" and row["model"] == "base" and row["source"] == "traffic"]
    checks["base_night_correct_10"] = sum(row["correct"] for row in night) == 10
    mio = [row for row in result_rows if row["dataset"] == "road333_holdout" and row["model"] == "base" and row["source"] == "mio"]
    checks["base_mio_holdout_correct_24"] = sum(row["correct"] for row in mio) == 24
    checks["all_eight_retained_sources_present"] = all(any(row["dataset"] == name for row in summary_rows) for name in
        ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test", "open_images_validation", "cinic10_imagenet"))
    checks["per_sample_rows"] = len(result_rows)
    (HERE / "evaluation_verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
