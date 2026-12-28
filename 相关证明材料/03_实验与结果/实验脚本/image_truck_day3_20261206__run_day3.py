#!/usr/bin/env python3
"""Day 3: single-variable experiments on the frozen 12x12 vehicle pipeline.

Cells (computer integer inference only, nothing deployed):
  baseline_delivered   archived marked views + delivered head  (reproduces Day-1 numbers)
  margin16_frozen      margin-1.6 views + frozen delivered head
  no_context_frozen    full-crop views + frozen delivered head
  margin16_refit       margin-1.6 views + head refit on the same views
  no_context_refit     full-crop views + head refit on the same views
  date_balanced        baseline views + head refit with per-date equal truck mass
Methods per cell: always_car, ten_class, old_pair, delivered_head, guard_agree.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"),
                str(ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205"),
                str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
STUDY = ROOT / "03_实验与结果/results/bench/image_truck_day3_20261206"
DATA = Path("E:/codexproject/epv32_diverse_truck_sources_20261205")
TRAFFIC_ROOT = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic")
MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
READOUT = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz"

from train_cifar_int8 import forward_int8
from train_cifar_multiview import read_bundle
from train_truck_diverse_retained import as_pixels
from tools.cifar_quadrants import quadrant_features, scores_from_features
from subject_detail import crop_extent, detail
from vehicle_locator import decoded_rgb, frame
from aerial_crop import aerial_detail


def features_and_scores(images, model, cache):
    key = hash(images.tobytes())
    if key in cache:
        return cache[key]
    inputs = as_pixels(images)
    feats, scores = [], []
    for chunk in inputs.split(256):
        _, layers = forward_int8(chunk.numpy(), model[0], want_layers=True)
        feats.append(quadrant_features(layers["l2"], include_mean=True))
        scores.append(scores_from_features(layers["l2"], model[1]))
    result = (np.concatenate(feats), np.concatenate(scores))
    cache[key] = result
    return result


def fit_head(sets, date_balance=False):
    """The delivered fit (vehicle_readout.fit_readout), optionally with per-date
    equal truck mass inside the traffic training source."""
    features = np.concatenate([x for x, _, _, _ in sets]).astype(np.float64)
    target = np.concatenate([np.where(y == 9, 1., -1.) for _, _, y, _ in sets])
    mass = np.concatenate([
        np.where(y == 9, .5 / max(1, (y == 9).sum()), .5 / max(1, (y == 1).sum())) / len(sets)
        for _, _, y, _ in sets])
    if date_balance:
        y_all = np.concatenate([y for _, _, y, _ in sets])
        d_all = np.concatenate([d for _, _, _, d in sets])
        start = sum(len(s[1]) for s in sets[:-1])
        stop = start + len(sets[-1][1])
        index = np.arange(len(y_all))
        trucks = index[(index >= start) & (index < stop) & (y_all == 9)]
        per_date = defaultdict(list)
        for i in trucks:
            per_date[d_all[i]].append(i)
        share = .5 / len(sets) / len(per_date)
        for rows in per_date.values():
            mass[rows] = share / len(rows)
    mean = mass @ features
    centred = features - mean
    scale = np.maximum(np.sqrt(mass @ (centred ** 2)), 1.)
    normal = centred / scale
    gram = normal.T @ (mass[:, None] * normal)
    coef = np.linalg.solve(gram + .1 * np.eye(gram.shape[0]), normal.T @ (mass * target)) / scale
    bias = mass @ target - mean @ coef
    quant = 127 / np.abs(coef).max()
    return np.rint(coef * quant).astype(np.int8), np.int32(np.rint(bias * quant))


def run_cell(cell, note, mio_dev, night_dev, weight, bias, rows):
    mio_feats, mio_scores, mio_labels = mio_dev
    night_feats, night_scores, night_labels = night_dev
    cells = []
    for source, feats, scores, labels in (
            ("mio", mio_feats, mio_scores, mio_dev[2]),
            ("night", night_feats, night_scores, night_dev[2])):
        old = np.where(scores[:, 9] > scores[:, 1], 9, 1)
        votes = feats.astype(np.int32) @ weight.astype(np.int32) + bias
        new = np.where(votes > 0, 9, 1)
        methods = {
            "always_car": np.ones_like(labels),
            "ten_class": scores.argmax(1),
            "old_pair": old,
            "delivered_head": new,
            "guard_agree": np.where(new == old, new, old),
        }
        for method, pred in methods.items():
            car_n, car_d = int((pred[labels == 1] == 1).sum()), int((labels == 1).sum())
            truck_n, truck_d = int((pred[labels == 9] == 9).sum()), int((labels == 9).sum())
            rows.append({
                "cell": cell, "note": note, "method": method, "source": source,
                "car": f"{car_n}/{car_d}", "truck": f"{truck_n}/{truck_d}",
                "total": f"{car_n + truck_n}/{car_d + truck_d}",
                "recall_mean_pct": round(.5 * (car_n / car_d + truck_n / truck_d) * 100, 2),
            })


def main() -> None:
    model = read_bundle(MODEL)
    with np.load(READOUT, allow_pickle=False) as stored:
        base_weight, base_bias = stored["weight"], stored["bias"]

    traffic_arrays, mio_arrays, traffic_meta = {}, {}, {}
    for split in ("train", "dev"):
        with np.load(DATA / f"traffic_{split}.npz", allow_pickle=False) as stored:
            traffic_arrays[split] = {name: stored[name] for name in stored.files}
        with np.load(DATA / f"mio_{split}.npz", allow_pickle=False) as stored:
            mio_arrays[split] = {name: stored[name] for name in stored.files}
        traffic_meta[split] = {
            "labels": traffic_arrays[split]["labels"].astype(np.int32),
            "dates": np.asarray([row["date"] for row in
                                 csv.DictReader(open(ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/"
                                                     "traffic_splits.csv", encoding="utf-8-sig"))
                                 if row["split"] == split]),
        }

    cache = {}
    mio_dev = (*features_and_scores(mio_arrays["dev"]["images"], model, cache),
               mio_arrays["dev"]["labels"].astype(np.int32))
    mio_train = (*features_and_scores(mio_arrays["train"]["images"], model, cache),
                 mio_arrays["train"]["labels"].astype(np.int32),
                 np.full(len(mio_arrays["train"]["labels"]), "unknown", dtype=object))

    photo_meta = {}
    for row in csv.DictReader(open(TRAFFIC_ROOT / "photos.csv", encoding="utf-8-sig")):
        key = "|".join((row["group"], row["frame"], row["photo"], row["target"], row["label"]))
        photo_meta[key] = row

    variants = {}
    for variant in ("margin16", "no_context"):
        views = {}
        for split in ("train", "dev"):
            arrays = traffic_arrays[split]
            images = np.empty_like(arrays["images"])
            for index, identifier in enumerate(arrays["ids"].astype(str)):
                parts = identifier.split("|")
                key = "|".join((parts[1], parts[3], parts[4],
                                parts[6].split("=", 1)[1], parts[7].split("=", 1)[1]))
                meta = photo_meta[key]
                with Image.open(TRAFFIC_ROOT / "photos" / meta["photo"]) as opened:
                    photo = decoded_rgb(opened)
                    mark = (float(meta["x"]) + float(meta["width"]) / 2,
                            float(meta["y"]) + float(meta["height"]) / 2,
                            float(meta["width"]), float(meta["height"]), 1.)
                    if variant == "margin16":
                        images[index] = detail(photo, mark, margin=1.6, minimum=.04, confidence=.20)
                    else:
                        view, patch_shape = crop_extent(mark, 1.24, .04, rectangle=True)
                        patch = frame(photo, view, patch_shape)
                        images[index] = np.asarray(
                            Image.fromarray(patch).resize((32, 32), Image.Resampling.BILINEAR))
            views[split] = images
        variants[variant] = views

    def dev_cell(views):
        images = views["dev"]["images"] if isinstance(views["dev"], dict) else views["dev"]
        return (*features_and_scores(images, model, cache), traffic_meta["dev"]["labels"])

    def train_cell(views):
        images = views["train"]["images"] if isinstance(views["train"], dict) else views["train"]
        return (*features_and_scores(images, model, cache),
                traffic_meta["train"]["labels"],
                traffic_meta["train"]["dates"])

    rows = []
    run_cell("baseline_delivered", "archived views + delivered head",
             mio_dev, dev_cell(traffic_arrays), base_weight, base_bias, rows)
    run_cell("margin16_frozen", "margin 1.6 views + frozen head",
             mio_dev, dev_cell({"dev": variants["margin16"]["dev"]}), base_weight, base_bias, rows)
    run_cell("no_context_frozen", "full-crop views + frozen head",
             mio_dev, dev_cell({"dev": variants["no_context"]["dev"]}), base_weight, base_bias, rows)
    for variant in ("margin16", "no_context"):
        weight, bias = fit_head([mio_train, train_cell(variants[variant])])
        run_cell(f"{variant}_refit", f"{variant} views + refit head",
                 mio_dev, dev_cell({"dev": variants[variant]["dev"]}), weight, bias, rows)
    weight, bias = fit_head([mio_train, train_cell(traffic_arrays)], date_balance=True)
    run_cell("date_balanced", "baseline views + per-date equal truck mass fit",
             mio_dev, dev_cell(traffic_arrays), weight, bias, rows)

    STUDY.mkdir(parents=True, exist_ok=True)
    with (STUDY / "day3_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in results if False else rows:
        print(row)


if __name__ == "__main__":
    main()
