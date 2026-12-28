"""Train and select two INT8 classification rows while freezing both convolution layers."""

import argparse
import csv
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_vehicle_margin_20261205"))
from train_vehicle_rows import VEHICLES, extract, inputs, objective, read_bundle
from train_cifar_pet_rows import decode, encode, export
from train_cifar_int8 import requant_int8
from diagnose_cifar_transfer import raw_images, table


def picture_data(source, key):
    with np.load(source) as data:
        images = data[key]
        labels = data["labels"]
    if images.ndim == 5:
        images = images[-1]
    return images.transpose(0, 3, 1, 2), labels


def measure(head, parts, camera_names):
    counts = {}
    for name, (features, old, labels) in parts.items():
        weight, bias, multiplier, shift = head
        rows = list(VEHICLES)
        scores = old.copy()
        dot = features.astype(np.int64) @ weight[rows].astype(np.int64).T
        scores[:, rows] = requant_int8(dot + bias[rows], multiplier[rows], shift, 0)
        right = scores.argmax(1) == labels
        counts[name] = int(right.sum())
        if name == "cifar":
            continue
        for category, label in zip(("car", "truck"), rows, strict=True):
            counts[name + "_" + category] = int(right[labels == label].sum())
    fractions = []
    for name in camera_names:
        for category, label in zip(("car", "truck"), VEHICLES, strict=True):
            n = np.count_nonzero(parts[name][2] == label)
            if n:
                fractions.append(counts[name + "_" + category] / n)
    return dict(camera_balanced=float(np.mean(fractions)), **counts)


def weighted_data(parts, camera_mass):
    prepared = list(inputs(parts.values()))
    row_mass = np.concatenate([np.full(len(value[2]), camera_mass if name == "mio" else 1.)
                               for name, value in parts.items()])
    weights = prepared[3] * row_mass
    prepared[3] = weights / weights.sum()
    return tuple(prepared)


def fit(name, source, training, development, camera_names, out, truck_only):
    model = read_bundle(source)
    head = model[1]
    part_names = list(training)
    train = dict(zip(part_names, extract(model, training.values()), strict=True))
    models = dict(zip(development, extract(model, development.values()), strict=True))
    original = measure(head, models, camera_names)
    original_row = dict(start=name, training="original", mass=0., ridge=0., fraction=0., **original)
    candidates = [(original_row, head)]
    theta = decode(head, classes=VEHICLES)
    active = (9,) if truck_only else VEHICLES
    active_theta = theta[-len(active):]
    for training_name in ("automatic", "automatic_and_annotated"):
        copies = [train["automatic"]]
        if training_name == "automatic_and_annotated":
            copies.append(train["annotated"])
        fixed_camera = tuple(np.concatenate(entries) for entries in zip(*copies, strict=True))
        parts = {"mio": fixed_camera, "bdd": train["bdd"], "cifar": train["cifar"]}
        for mass in (1., 3., 6.):
            prepared = weighted_data(parts, mass)
            for ridge in (.02, .12):
                solve = partial(objective, anchor=theta, data=prepared, ridge=ridge, emphasis=.25)
                def loss(flat):
                    combined = np.r_[theta[:-len(active)].ravel(), flat]
                    value, gradient = solve(combined)
                    return value, gradient[-len(flat):]

                fitted = minimize(loss, active_theta.ravel(), method="L-BFGS-B", jac=True,
                                  options={"maxiter": 65})
                delta = fitted.x.reshape(active_theta.shape) - active_theta
                fractions = (.10, .20, .30, .45, .55, .80, 1.) if truck_only else (.30, .55, .80, 1.)
                for fraction in fractions:
                    trial = encode(active_theta + fraction * delta, head, classes=active)
                    row = measure(trial, models, camera_names)
                    candidates.append((dict(start=name, training=training_name, mass=mass,
                                            ridge=ridge, fraction=fraction, **row), trial))

    def priority(item):
        row, _ = item
        road_loss = (row["bdd"] - original["bdd"]) / len(development["bdd"][1])
        cifar_loss = (row["cifar"] - original["cifar"]) / len(development["cifar"][1])
        cars_preserved = not truck_only or row["bdd_car"] >= original["bdd_car"] - 3
        return (road_loss >= -.03 and cifar_loss >= -.015 and cars_preserved,
                row["camera_balanced"] + .15 * road_loss + .20 * cifar_loss)

    selected, selected_head = max(candidates, key=priority)
    table(out / (name + "_development.csv"), [row for row, _ in candidates])
    selected = dict(**selected, camera_gain=selected["camera_balanced"] - original["camera_balanced"])
    if selected["fraction"]:
        export(out / name, source, selected_head)
    print(name, "original", original, "selected", selected, flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mio", type=Path, required=True)
    parser.add_argument("--aau", type=Path, required=True)
    parser.add_argument("--road", type=Path, required=True)
    parser.add_argument("--cifar-training", type=Path, required=True)
    parser.add_argument("--cifar-development", type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truck-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)

    images, labels = raw_images(args.cifar_training)
    generator = np.random.default_rng(6961)
    taken = np.concatenate([generator.permutation(np.flatnonzero(labels == label))[:400]
                            for label in range(10)])
    training = {
        "automatic": picture_data(args.mio, "automatic"),
        "annotated": picture_data(args.mio, "annotated"),
        "bdd": picture_data(args.road / "training.npz", "images"),
        "cifar": (images[taken], labels[taken]),
    }
    images, labels = picture_data(args.aau / "development.npz", "automatic")
    with (args.aau / "development.csv").open(encoding="utf8", newline="") as stream:
        groups = np.array([row["group"] for row in csv.DictReader(stream)])
    camera_names = sorted(set(groups))
    development = {name: (images[groups == name], labels[groups == name]) for name in camera_names}
    development["bdd"] = picture_data(args.road / "development.npz", "images")
    development["cifar"] = raw_images(args.cifar_development)
    with threadpool_limits(limits=4, user_api="blas"):
        selections = [fit(source.name, source, training, development, camera_names, args.out,
                          args.truck_only)
                      for source in args.start]
    table(args.out / "selected.csv", selections)


if __name__ == "__main__":
    main()
