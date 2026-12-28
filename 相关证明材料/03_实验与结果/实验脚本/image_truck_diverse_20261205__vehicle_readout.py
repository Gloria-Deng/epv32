"""Compare a frozen 12x12 vehicle classifier and one INT8 readout on development images."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools.cifar_quadrants import quadrant_features, scores_from_features
from train_cifar_int8 import forward_int8
from train_cifar_multiview import read_bundle
from train_truck_diverse_retained import as_pixels


def read_views(path, model):
    with np.load(path) as data:
        inputs = as_pixels(data["images"])
        labels = data["labels"].astype(np.int32)
    params, head = model
    features, scores = [], []
    for batch in inputs.split(256):
        _, layers = forward_int8(batch.numpy(), params, want_layers=True)
        features.append(quadrant_features(layers["l2"], include_mean=True))
        scores.append(scores_from_features(layers["l2"], head))
    return np.concatenate(features), np.concatenate(scores), labels


def fit_readout(sets):
    # Assign the same total weight to cars and trucks within each training source.
    features = np.concatenate([x for x, _, _ in sets]).astype(np.float64)
    target = np.concatenate([np.where(y == 9, 1., -1.) for _, _, y in sets])
    mass = np.concatenate([np.where(y == 9, .5 / (y == 9).sum(), .5 / (y == 1).sum()) / len(sets)
                           for _, _, y in sets])
    mean = mass @ features
    centred = features - mean
    scale = np.maximum(np.sqrt(mass @ (centred ** 2)), 1.)
    normal = centred / scale
    gram = normal.T @ (mass[:, None] * normal)
    coef = np.linalg.solve(gram + .1 * np.eye(gram.shape[0]), normal.T @ (mass * target)) / scale
    bias = mass @ target - mean @ coef
    quant = 127 / np.abs(coef).max()
    return np.rint(coef * quant).astype(np.int8), np.int32(np.rint(bias * quant))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("E:/codexproject/epv32_diverse_truck_sources_20261205"))
    parser.add_argument("--model", type=Path, default=ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sources = ("mio", "traffic")
    model = read_bundle(args.model)
    training = [read_views(args.data / f"{name}_train.npz", model) for name in sources]
    weight, bias = fit_readout(training)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "vehicle_readout.npz", weight=weight, bias=bias)
    csv_path = args.out / "vehicle_readout_dev.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "method", "car_correct", "cars", "truck_correct", "trucks", "total_correct", "balanced_accuracy"))
        for source in sources:
            features, scores, labels = read_views(args.data / f"{source}_dev.npz", model)
            vote = features.astype(np.int32) @ weight.astype(np.int32) + bias
            predictions = {
                "ten_class": scores.argmax(1),
                "always_car": np.full_like(labels, 1),
                "old_pair": np.where(scores[:, 9] > scores[:, 1], 9, 1),
                "frozen_readout": np.where(vote > 0, 9, 1),
            }
            for method, predicted in predictions.items():
                car, truck = labels == 1, labels == 9
                car_ok = int((predicted[car] == 1).sum())
                truck_ok = int((predicted[truck] == 9).sum())
                balanced = .5 * (car_ok / car.sum() + truck_ok / truck.sum())
                writer.writerow((source, method, car_ok, car.sum(), truck_ok, truck.sum(), car_ok + truck_ok, f"{balanced:.6f}"))
    print(csv_path)


if __name__ == "__main__":
    main()
