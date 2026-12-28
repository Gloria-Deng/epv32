"""Train matched vehicle classifiers with and without balance across visible viewpoints."""

import argparse
import csv
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch


FIXED = Path(__file__).resolve().parents[1] / "image_fixed_vehicle_20261205"
sys.path.insert(0, str(FIXED))
from fit_camera_vehicle_rows import (
    VEHICLES, decode, encode, export, extract, inputs, measure, objective, picture_data,
    raw_images, read_bundle, table,
)


def data_sets(args):
    with np.load(args.vod) as source:
        direction = source["directions"]
        label = source["labels"]
        # Each photo contributes an automatic context and a detail view. Marked views are built for
        # diagnosis and are kept out of this paired training.
        x = np.concatenate((source["context"], source["detail"])).transpose(0, 3, 1, 2)
    training = {
        "vod": (x, np.tile(label, 2)),
        "mio": picture_data(args.mio, "automatic"),
        "bdd": picture_data(args.road / "training.npz", "images"),
    }
    x, label = raw_images(args.cifar_training)
    rng = np.random.default_rng(20261345)
    positions = np.concatenate([rng.permutation(np.flatnonzero(label == c))[:400] for c in range(10)])
    training["cifar"] = x[positions], label[positions]

    images, labels = picture_data(args.aau / "development.npz", "automatic")
    with (args.aau / "development.csv").open(encoding="utf8", newline="") as stream:
        groups = np.array([row["group"] for row in csv.DictReader(stream)])
    camera_names = sorted(set(groups))
    validation = {key: (images[groups == key], labels[groups == key]) for key in camera_names}
    validation["bdd"] = picture_data(args.road / "development.npz", "images")
    validation["cifar"] = raw_images(args.cifar_development)
    return training, validation, np.tile(direction, 2), camera_names


def weights(extracted, directions, strength, view_balance):
    prepared = list(inputs(extracted.values()))
    label = extracted["vod"][2]
    per_view = np.ones(len(label))
    if view_balance:
        for category in VEHICLES:
            members = label == category
            views = np.unique(directions[members])
            for direction in views:
                mask = members & (directions == direction)
                per_view[mask] = members.sum() / (len(views) * mask.sum())
    influence = np.concatenate([strength * per_view, np.ones(sum(len(x[2]) for x in list(extracted.values())[1:]))])
    influence *= prepared[3]
    prepared[3] = influence / influence.sum()
    return tuple(prepared)


def train(start, training, development, directions, camera_names, out):
    model = read_bundle(start)
    head = model[1]
    data = dict(zip(training, extract(model, training.values()), strict=True))
    validation = dict(zip(development, extract(model, development.values()), strict=True))
    before = measure(head, validation, camera_names)
    theta = decode(head, classes=VEHICLES)
    all_rows, selected = [], []
    print(start.name, "original", before, flush=True)

    def priority(item):
        row, _ = item
        shift_bdd = (row["bdd"] - before["bdd"]) / len(development["bdd"][1])
        shift_cifar = (row["cifar"] - before["cifar"]) / len(development["cifar"][1])
        return (shift_bdd >= -.025 and shift_cifar >= -.015,
                row["camera_balanced"] + .15 * shift_bdd + .20 * shift_cifar)

    for treatment in ("ordinary", "balanced"):
        candidates = []
        before_row = dict(start=start.name, training=treatment, mass=0., ridge=0., fraction=0., **before)
        candidates.append((before_row, head))
        for strength in (1., 2., 4.):
            weighted = weights(data, directions, strength, treatment == "balanced")
            for ridge in (.02, .10):
                loss = partial(objective, anchor=theta, data=weighted, ridge=ridge, emphasis=.25)
                fitted = minimize(loss, theta.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 65})
                delta = fitted.x.reshape(theta.shape) - theta
                for fraction in (.20, .40, .65, .85):
                    converted = encode(theta + delta * fraction, head, classes=VEHICLES)
                    row = measure(converted, validation, camera_names)
                    candidates.append((dict(start=start.name, training=treatment, mass=strength,
                                            ridge=ridge, fraction=fraction, **row), converted))
        chosen, weights_selected = max(candidates, key=priority)
        export(out / (start.name + "_" + treatment), start, weights_selected)
        all_rows.extend(row for row, _ in candidates)
        selected.append(chosen)
        print(start.name, treatment, chosen, flush=True)
    table(out / (start.name + "_development.csv"), all_rows)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vod", "mio", "aau", "road", "cifar-training", "cifar-development", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    datasets = data_sets(args)
    selected = []
    with threadpool_limits(limits=4, user_api="blas"):
        for start in args.start:
            selected.extend(train(start, *datasets, args.out))
    table(args.out / "selected.csv", selected)


if __name__ == "__main__":
    main()
