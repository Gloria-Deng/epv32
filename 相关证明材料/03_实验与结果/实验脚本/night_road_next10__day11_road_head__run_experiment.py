#!/usr/bin/env python3
"""Fit and evaluate small INT8 road readouts on the frozen 128 pooled features."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = Path("E:/codexproject/day11_road_head")
DAY5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day5_crop_aspect"
DAY6 = ROOT / "03_实验与结果/results/bench/night_road_next10/day6_int8_candidate"
BASE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
DEF = ROOT / "03_实验与结果/results/bench/night_road_next10/day11_vehicle_definitions"
ALL = Path("E:/codexproject/epv32_cifar102_adaptation_20261205/all_sources.npz")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from train_cifar_multiview import read_bundle
from train_cifar_int8 import forward_int8, build_model
from train_truck_diverse_retained import as_pixels
from tools.cifar_quadrants import quadrant_features, scores_from_features


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def features(rgb, params, head):
    pixels = as_pixels(rgb)
    fs, ss = [], []
    for batch in pixels.split(256):
        _, layers = forward_int8(batch.numpy(), params, want_layers=True)
        fs.append(quadrant_features(layers["l2"], include_mean=True))
        ss.append(scores_from_features(layers["l2"], head))
    return np.concatenate(fs).astype(np.int8), np.concatenate(ss).astype(np.int16)


def road_file(path, name):
    with np.load(path, allow_pickle=False) as data:
        return data["images"].copy(), data["labels"].copy(), data["ids"].astype(str)


def concat(parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def generic_train():
    paths = [Path("E:/codexproject/epv32_cifar102_adaptation_20261205/cifar102_split_train.npz"),
             Path("E:/codexproject/epv32_image_20261205/stl10-train-cifar9.npz"),
             Path("E:/codexproject/epv32_source_robustness_20261205/coco_train.npz"),
             Path("E:/codexproject/epv32_domain_train_20261205/sets/training.npz")]
    rng = np.random.default_rng(20261207)
    images, labels, ids = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            x, y = data["images"], data["labels"]
        chosen = rng.choice(len(y), size=min(1000, len(y)), replace=False)
        images.append(x[chosen])
        labels.append(y[chosen])
        ids.extend(f"{path.stem}_{i}" for i in chosen)
    return np.concatenate(images), np.concatenate(labels).astype(np.int64), np.asarray(ids)


def prepare():
    params, head = read_bundle(BASE)
    datasets = {}
    road_parts = {"train": [], "dev": []}
    for split in ("train", "dev"):
        for source in ("mio", "traffic"):
            for definition in ("explicit", "broad"):
                name = f"{definition}_{source}_{split}"
                rgb, labels, ids = road_file(Path(f"E:/codexproject/epv32_day11_vehicle_definitions/{definition}_{source}_{split}.npz"), name)
                datasets[name] = (rgb, labels, ids)
                if definition == "explicit":
                    road_parts[split].append((rgb, labels, ids))
    for split in ("train", "dev", "holdout"):
        rgb, labels, ids = road_file(WORK / f"other_{split}.npz", f"other_{split}")
        datasets[f"other_{split}"] = (rgb, labels, ids)
    datasets["road_train"] = concat(road_parts["train"])
    datasets["road_dev"] = concat(road_parts["dev"])
    with np.load(DAY5 / "corrected_pixel_training_1p24_views.npz", allow_pickle=False) as data:
        rgb, labels, ids = data["rgb"].copy(), data["labels"].copy(), data["ids"].astype(str)
    datasets["road_holdout"] = (rgb, labels.astype(np.int64), ids)
    targets = {r["target_id"]: r for r in read_csv(ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split/targets.csv")}
    ann_by_id = {r["annotation_id"]: r for r in read_csv(ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split/annotations.csv")}
    explicit_mask = []
    for ident in ids:
        target = targets[str(ident)]
        ann = ann_by_id[target["matched_json_annotation_ids"]] if target["matched_json_annotation_ids"] else ann_by_id[
            next(r["annotation_id"] for r in ann_by_id.values() if r["registered_target_id"] == str(ident))]
        explicit_mask.append(ann["source_class"] in {"car", "Car", "articulated_truck", "single_unit_truck", "Trucks"})
    explicit_mask = np.asarray(explicit_mask)
    datasets["road_holdout_explicit"] = (rgb[explicit_mask], labels.astype(np.int64)[explicit_mask], ids[explicit_mask])
    datasets["generic_train"] = generic_train()
    saved = {}
    for name, (rgb, labels, ids) in datasets.items():
        fs, ss = features(rgb, params, head)
        saved[f"{name}_features"] = fs
        saved[f"{name}_scores"] = ss
        saved[f"{name}_labels"] = labels
        saved[f"{name}_ids"] = ids.astype(str)
        print(name, len(labels), dict(Counter(labels)), flush=True)
    # Existing archived integer scores provide an independent check and the complete eight-source denominator.
    with np.load(ALL, allow_pickle=False) as data:
        all_images, all_labels = data["images"], data["labels"]
    slices = (("cifar10", 0, 10000), ("cifar101", 10000, 12000), ("cifar102", 12000, 14000),
              ("stl10", 14000, 21200), ("coco", 21200, 21469), ("open_images_test", 21469, 21981),
              ("open_images_validation", 21981, 22365), ("cinic10_imagenet", 22365, 23645))
    for name, start, stop in slices:
        fs, ss = features(all_images[start:stop], params, head)
        saved[f"{name}_features"] = fs
        saved[f"{name}_scores"] = ss
        saved[f"{name}_labels"] = all_labels[start:stop]
        saved[f"{name}_ids"] = np.asarray([f"{name}_{i}" for i in range(start, stop)])
        print(name, stop - start, flush=True)
    np.savez_compressed(WORK / "features.npz", **saved)
    with np.load(DAY6 / "integer_results.npz", allow_pickle=False) as archived:
        checks = {}
        for name, _, _ in slices:
            checks[name] = bool(np.array_equal(saved[f"{name}_scores"], archived[f"{name}_base_scores"]))
    write_json(HERE / "feature_checks.json", checks)
    if not all(checks.values()):
        raise RuntimeError("recomputed baseline scores differ from day-6 archive")


def fit_bias(features, scores, labels):
    # Ten additive INT8 corrections only. A fixed small L2 penalty and a +/-4 bound keep the change minor.
    from scipy.optimize import minimize
    from scipy.special import softmax
    rng = np.random.default_rng(20261207)
    split = rng.random(len(labels)) < .8
    x, y = scores[split].astype(np.float64), labels[split]
    counts = np.bincount(y, minlength=10)
    weights = 1.0 / np.maximum(counts[y], 1)
    weights /= weights.sum()

    def objective(delta):
        logits = x + delta
        loss = -(weights * (logits[np.arange(len(y)), y] - np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) - logits.max(1))).sum()
        return loss + .0005 * np.dot(delta, delta)

    result = minimize(objective, np.zeros(10), method="L-BFGS-B", bounds=[(-4, 4)] * 10)
    return np.rint(result.x).astype(np.int16)


def fit_road(datasets):
    names = ("mio", "traffic", "other", "generic")
    # Equal class mass within each source; source totals 30/30/20/20 percent.
    totals = {"mio": .30, "traffic": .30, "other": .20, "generic": .20}
    xs, ys, ws = [], [], []
    for name in names:
        x = datasets[name]["features"].astype(np.float64)
        y = np.where(datasets[name]["labels"] == 1, 0, np.where(datasets[name]["labels"] == 9, 1, 2))
        w = np.zeros(len(y))
        for label in np.unique(y):
            chosen = y == label
            w[chosen] = totals[name] / (len(np.unique(y)) * chosen.sum())
        xs.append(x)
        ys.append(y)
        ws.append(w)
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    mean = w @ x
    scale = np.maximum(np.sqrt(w @ ((x - mean) ** 2)), 1.)
    model = LogisticRegression(C=.03, max_iter=1000, solver="lbfgs")
    model.fit((x - mean) / scale, y, sample_weight=w * len(y))
    coef = model.coef_ / scale[None, :]
    bias = model.intercept_ - mean @ coef.T
    quant = 127. / np.max(np.abs(coef))
    qw = np.rint(coef * quant).astype(np.int8)
    qb = np.rint(bias * quant).astype(np.int32)
    np.savez(HERE / "road_readout.npz", weights=qw, bias=qb, mean=mean, scale=scale,
             float_weights=coef, float_bias=bias, source_mass=totals, regularization_C=.03)
    return qw, qb


def predict_variants(scores, fs, delta, road_weights, road_bias, old_weights=None, old_bias=None):
    base = scores.astype(np.int16)
    bias_scores = np.clip(base + delta[None, :], -128, 127).astype(np.int16)
    vote = fs.astype(np.int32) @ road_weights.astype(np.int32).T + road_bias
    road_label = vote.argmax(1)
    # Keep all ten classes. Only car and truck receive a bounded additive correction.
    small = base.copy()
    small[:, 1] = np.clip(small[:, 1].astype(np.int32) + np.clip(vote[:, 0] // 8, -32, 32), -128, 127)
    small[:, 9] = np.clip(small[:, 9].astype(np.int32) + np.clip(vote[:, 1] // 8, -32, 32), -128, 127)
    small[road_label == 2] = base[road_label == 2]
    small_pred = small.argmax(1)
    small_pred[road_label == 2] = 10
    force_pred = np.where(road_label == 2, 10, np.where(road_label == 0, 1, 9))
    result = {"formal_ten": base.argmax(1), "bias10": bias_scores.argmax(1), "road_small": small_pred,
              "road_force": force_pred, "always_car": np.full(len(base), 1),
              "old_pair": np.where(base[:, 9] > base[:, 1], 9, 1)}
    if old_weights is not None:
        old_vote = fs.astype(np.int32) @ old_weights.astype(np.int32).T + old_bias
        result["old_vehicle_head"] = np.where(old_vote > 0, 9, 1)
    return result, vote


def metrics(labels, pred):
    labels, pred = np.asarray(labels), np.asarray(pred)
    car, truck = labels == 1, labels == 9
    covered = np.isin(pred, (1, 9))
    return dict(total=len(labels), correct=int((pred == labels).sum()),
                car_total=int(car.sum()), car_correct=int((car & (pred == 1)).sum()),
                truck_total=int(truck.sum()), truck_correct=int((truck & (pred == 9)).sum()),
                covered=int(covered.sum()), vehicle_coverage=float(covered.mean()) if len(labels) else None,
                true_vehicle_coverage=float(covered[car | truck].mean()) if (car | truck).any() else None,
                false_vehicle=int((~np.isin(labels, (1, 9)) & covered).sum()),
                other_vehicle_false_vehicle=int(((labels == 10) & covered).sum()),
                nonvehicle_false_vehicle=int(((labels == 10) & covered).sum()),
                fallback_other=int((pred == 10).sum()), other_eight=int((~np.isin(pred, (1, 9, 10))).sum()))


def evaluate():
    data = np.load(WORK / "features.npz", allow_pickle=False)
    road_names = ("road_train", "road_dev", "road_holdout", "other_train", "other_dev", "other_holdout")
    # Training fit uses explicit-definition task-1 inputs and separate generic/other crops.
    fit_sets = {}
    for source in ("mio", "traffic"):
        fit_sets[source] = {key: data[f"explicit_{source}_train_{key}"] for key in ("features", "scores", "labels")}
    fit_sets["other"] = {key: data[f"other_train_{key}"] for key in ("features", "scores", "labels")}
    fit_sets["generic"] = {key: data[f"generic_train_{key}"] for key in ("features", "scores", "labels")}
    rw, rb = fit_road(fit_sets)
    # Bias fit sees all ten classes, including generic training images.
    fit_labels = np.concatenate([fit_sets[n]["labels"] for n in ("mio", "traffic", "generic")])
    fit_scores = np.concatenate([fit_sets[n]["scores"] for n in ("mio", "traffic", "generic")])
    fit_features = np.concatenate([fit_sets[n]["features"] for n in ("mio", "traffic", "generic")])
    delta = fit_bias(fit_features, fit_scores, fit_labels)
    old_path = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz"
    with np.load(old_path, allow_pickle=False) as old:
        old_weights, old_bias = old["weight"], old["bias"]
    all_names = (*road_names, "road_holdout_explicit", "generic_train", "cifar10", "cifar101", "cifar102", "stl10", "coco",
                 "open_images_test", "open_images_validation", "cinic10_imagenet")
    rows, sample_rows, saved = [], [], {}
    crop_categories = {r["id"]: r["category"] for r in read_csv(HERE / "other_crop_manifest.csv")}
    for name in all_names:
        labels, scores, fs = data[f"{name}_labels"], data[f"{name}_scores"], data[f"{name}_features"]
        predictions, votes = predict_variants(scores, fs, delta, rw, rb, old_weights, old_bias)
        for method, pred in predictions.items():
            saved[f"{name}_{method}_predictions"] = pred
            row = dict(dataset=name, method=method, **metrics(labels, pred))
            rows.append(row)
            if name in {"road_dev", "road_holdout", "road_holdout_explicit"} or name.startswith("other_"):
                source_ids = data[f"{name}_ids"]
                if name.startswith("road_holdout"):
                    target_sources = {r["target_id"]: r["source"] for r in read_csv(ROOT / "03_实验与结果/results/bench/night_road_next10/day1_data_split/targets.csv")}
                    is_mio = np.asarray([target_sources[str(i)] == "mio" for i in source_ids])
                else:
                    is_mio = np.asarray([str(i).startswith("MIO") for i in source_ids])
                for source, chosen in (("mio", is_mio), ("traffic", ~is_mio)):
                    if chosen.any():
                        rows.append(dict(dataset=f"{name}_{source}", method=method, **metrics(labels[chosen], pred[chosen])))
            if name.startswith("other_"):
                for category in sorted(set(crop_categories[str(i)] for i in data[f"{name}_ids"])):
                    chosen = np.asarray([crop_categories[str(i)] == category for i in data[f"{name}_ids"]])
                    rows.append(dict(dataset=f"{name}_{category}", method=method, **metrics(labels[chosen], pred[chosen])))
            for i, (label, prediction) in enumerate(zip(labels, pred)):
                sample_rows.append(dict(dataset=name, method=method, sample_id=str(data[f"{name}_ids"][i]),
                                        category=crop_categories.get(str(data[f"{name}_ids"][i]), "registered_vehicle" if int(label) in (1, 9) else "generic_other"),
                                        label=int(label), prediction=int(prediction), correct=int(prediction == label),
                                        road_vote_car=int(votes[i, 0]), road_vote_truck=int(votes[i, 1]), road_vote_other=int(votes[i, 2])))
        print(name, {m: int((p == labels).sum()) for m, p in predictions.items()}, flush=True)
    np.savez_compressed(HERE / "predictions.npz", **saved)
    write_csv(HERE / "metrics.csv", rows)
    write_csv(HERE / "per_sample.csv", sample_rows)
    np.savez(HERE / "bias10.npz", delta=delta)
    summary = dict(bias10_delta=delta.tolist(), road_weights_shape=list(rw.shape), road_bias=rb.tolist(),
                   road_parameter_bytes=int(rw.nbytes + rb.nbytes), generic_mode="formal_ten uses the unchanged archived INT8 scores",
                   source_mass={"mio": .30, "traffic": .30, "other": .20, "generic": .20}, C=.03,
                   fit_samples={n: len(fit_sets[n]["labels"]) for n in fit_sets},
                   no_vehicle_confirmed_available=False)
    write_json(HERE / "fit_summary.json", summary)


def teacher():
    # Same-image 32x32 float teacher. This is an offline information check, not a proposed firmware model.
    data = np.load(WORK / "features.npz", allow_pickle=False)
    model = build_model()
    model.load_state_dict(torch.load(ROOT / "03_实验与结果/results/bench/cifar_float_state.pt", map_location="cpu", weights_only=True))
    model.eval()
    rows = []
    with torch.inference_mode():
        for split in ("dev", "holdout"):
            if split == "dev":
                parts = [road_file(Path(f"E:/codexproject/epv32_day11_vehicle_definitions/explicit_{s}_dev.npz"), s) for s in ("mio", "traffic")]
                rgb, labels, ids = concat(parts)
            else:
                with np.load(DAY5 / "corrected_pixel_training_1p24_views.npz", allow_pickle=False) as stored:
                    rgb, labels, ids = stored["rgb"].copy(), stored["labels"].copy(), stored["ids"].astype(str)
            pred32, pred12 = [], []
            for batch in torch.from_numpy(rgb).float().div(127.5).sub(1).permute(0, 3, 1, 2).split(256):
                pred32.append(model(batch.contiguous(memory_format=torch.channels_last)).argmax(1).numpy())
            student_scores = data[f"road_{split}_scores"]
            for start in range(0, len(student_scores), 256):
                pred12.append(student_scores[start:start + 256].argmax(1))
            pred32, pred12 = np.concatenate(pred32), np.concatenate(pred12)
            for i, ident in enumerate(ids):
                rows.append(dict(split=split, sample_id=str(ident), label=int(labels[i]), teacher32_prediction=int(pred32[i]),
                                 student12_prediction=int(pred12[i]), teacher32_correct=int(pred32[i] == labels[i]),
                                 student12_correct=int(pred12[i] == labels[i])))
            print("teacher", split, int((pred32 == labels).sum()), "/", len(labels), "student", int((pred12 == labels).sum()), flush=True)
    write_csv(HERE / "teacher32.csv", rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "evaluate", "teacher"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "prepare"):
        prepare()
    if args.stage in ("all", "evaluate"):
        evaluate()
    if args.stage in ("all", "teacher"):
        teacher()


if __name__ == "__main__":
    main()
