"""Retrain the cat and dog rows of the fixed INT8 image classifier."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import partial
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle


PETS = (3, 5)
REPORT_CLASSES = (1, *PETS, 9)
VEHICLES = (1, 9)
FIXED = (0, 1, 2, 4, 6, 7, 8, 9)
TEMPERATURE = 6.


def decode(head, classes=PETS):
    weights, bias, multiplier, shift = head
    rows = np.asarray(classes)
    factors = multiplier[rows].astype(np.float64) / 2.**(31+shift)
    return np.c_[weights[rows]*factors[:, None]*127, bias[rows]*factors]


def encode(theta, head, classes=PETS):
    weights, bias, multiplier, shift = head
    scale = 2.**(31+shift)
    weights, bias, multiplier = weights.copy(), bias.copy(), multiplier.copy()
    for row, target in zip(theta, classes, strict=True):
        raw = row[:-1]/127
        unit = np.clip(np.max(np.abs(raw))/127, 1/scale, (2**31-1)/scale)
        weights[target] = np.clip(np.rint(raw/unit), -127, 127).astype(np.int8)
        bias[target] = round(row[-1]/unit)
        multiplier[target] = round(unit*scale)
    return weights, bias, multiplier, shift


def export(out, source, head):
    out.mkdir(exist_ok=True)
    weights, bias, multiplier, shift = head
    np.savez(out/"cifar_quadrants.npz", weights=weights, bias=bias, multiplier=multiplier, shift=shift)
    copyfile(source/"cifar_int8.h", out/"cifar_int8.h")


def pack(parts):
    features, scores, labels, sample_mass = [], [], [], []
    for input_rows, old, target in parts:
        features.append(input_rows)
        scores.append(old)
        labels.append(target)
        sample_mass.append(np.full(len(target), 1/(len(parts)*len(target))))
    x = np.c_[np.concatenate(features).astype(np.float64)/127, np.ones(sum(map(len, labels)))]
    previous = np.concatenate(scores)
    truth = np.concatenate(labels)
    destination = np.select((truth == PETS[0], truth == PETS[1]), (0, 1), default=2)
    other = previous[:, FIXED].max(1)
    protected = np.isin(truth, VEHICLES) & (previous.argmax(1) == truth)
    return x, destination, other, protected, np.concatenate(sample_mass)


def objective(flat, anchor, dataset, ridge, pet_mass, pair_margin, vehicle_margin):
    x, target, other, protected, mass = dataset
    theta = flat.reshape(anchor.shape)
    pet = np.isin(target, (0, 1))
    weight = mass * np.where(pet, pet_mass, 1.)
    scores = np.c_[x @ theta.T, other]
    scores[target == 0, 1] += pair_margin
    scores[target == 1, 0] += pair_margin
    scores[protected, :2] += vehicle_margin
    scores /= TEMPERATURE
    rows = np.arange(len(target))
    probability = softmax(scores, axis=1)
    difference = np.logaddexp(np.logaddexp(scores[:, 0], scores[:, 1]), scores[:, 2]) - scores[rows, target]
    probability[rows, target] -= 1
    delta = theta-anchor
    penalty = ridge/delta.size
    value = weight @ difference + penalty*np.sum(delta*delta)
    gradient = (weight[:, None]*probability[:, :2]).T @ x / TEMPERATURE + 2*penalty*delta
    return value, gradient.ravel()


def report(name, parts, head, previous=None):
    weights, bias, multiplier, shift = head
    record = {"candidate": name}
    for source, (features, scores, truth) in zip(SOURCES, parts, strict=True):
        updated = scores.copy()
        sums = features.astype(np.int64) @ weights[list(PETS)].astype(np.int64).T + bias[list(PETS)]
        updated[:, list(PETS)] = requant_int8(sums, multiplier[list(PETS)], shift, 0)
        prediction = updated.argmax(1)
        success = prediction == truth
        masks = (np.ones(len(truth), dtype=bool), *(truth == label for label in REPORT_CLASSES))
        for label, subset in zip(("all", "car", "cat", "dog", "truck"), masks, strict=True):
            key = f"{source}_{label}"
            record[key] = int(success[subset].sum())
            record[key+"_n"] = int(subset.sum())
            if previous is not None:
                record[key+"_vs_cat_only"] = record[key]-previous[key]
    return record


def ranking(row):
    def changes(group):
        return np.asarray([row[f"{name}_{group}_vs_cat_only"]/row[f"{name}_{group}_n"] for name in SOURCES])

    cat, dog, car, truck, total = map(changes, ("cat", "dog", "car", "truck", "all"))
    pets = (cat+dog)/2
    vehicle = (car+truck)/2

    return (pets.mean()+.5*vehicle.mean()+.5*total.mean()
            +.4*pets.min()+.25*min(cat.min(), dog.min(), car.min(), truck.min()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--vehicle", type=Path,
                        default=ROOT/"03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected")
    parser.add_argument("--cat-only", type=Path,
                        default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, validation = load_parts(args)
    model = read_bundle(args.vehicle)
    _, original = model
    _, cat_only = read_bundle(args.cat_only)
    with threadpool_limits(limits=4, user_api="blas"):
        examples = extract(model, train)
        development = extract(model, validation)
        dataset = pack(examples)
        previous = report("cat_only", development, cat_only)
        rows = [(report("vehicle", development, original, previous), original),
                (report("cat_only", development, cat_only, previous), cat_only)]
        anchor = decode(cat_only)

        for pair_margin, vehicle_margin, ridge, pet_mass in (
            (0., 4., .02, 1.5), (3., 4., .02, 1.5), (3., 7., .02, 1.5),
            (3., 7., .006, 1.5), (3., 7., .006, 2.), (6., 7., .02, 2.),
            (6., 10., .006, 2.), (6., 10., .02, 2.5), (0., 10., .02, 2.5),
        ):
            solve = partial(objective, anchor=anchor, dataset=dataset, ridge=ridge,
                            pet_mass=pet_mass, pair_margin=pair_margin, vehicle_margin=vehicle_margin)
            result = minimize(solve, anchor.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 75})
            for fraction in (.4, .65, 1.):
                name = f"pair{pair_margin:g}_vehicle{vehicle_margin:g}_ridge{ridge:g}_pet{pet_mass:g}_fit{fraction:g}"
                weights = encode(anchor+fraction*(result.x.reshape(anchor.shape)-anchor), original)
                row = report(name, development, weights, previous)
                rows.append((row, weights))
            print(f"pair {pair_margin:g}, vehicle {vehicle_margin:g}, ridge {ridge:g}, pet {pet_mass:g}", flush=True)
        for row, _ in rows:
            row["development_score"] = ranking(row)
        order = sorted(rows, key=lambda entry: entry[0]["development_score"], reverse=True)
        selected, weights = order[0]
        table(args.out/"development.csv", [row for row, _ in order])
        export(args.out/"selected", args.vehicle, weights)
        for margin in (0, 6):
            name = f"pair{margin}_vehicle10_ridge0.02_pet2.5_fit1"
            weights = next(head for row, head in rows if row["candidate"] == name)
            export(args.out/f"pair_margin_{margin}", args.vehicle, weights)
        print("selected:", selected["candidate"], flush=True)


if __name__ == "__main__":
    main()
