"""Compare ordinary and hard-example training of two frozen-feature INT8 rows."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from diagnose_cifar_transfer import raw_images, table
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export


VEHICLES = (1, 9)
FIXED = (0, 2, 3, 4, 5, 6, 7, 8)
DOMAINS = (*SOURCES, "nico", "open")
GROUPS = {"all": None, "car": 1, "truck": 9, "cat": 3, "dog": 5}
TEMPERATURE = 6.


def partitions(path, manifest):
    with np.load(path) as sample:
        images, labels, size = sample["images"], sample["labels"], sample["groups"]
        photos = sample["photo_ids"]
    rng = np.random.default_rng(20261268)
    development = np.zeros(len(labels), dtype=bool)
    for label in VEHICLES:
        for group in ("small", "large"):
            positions = np.flatnonzero((labels == label) & (size == group))
            development[rng.permutation(positions)[:len(positions)//5]] = True
    table(manifest, [dict(open_images_id=photo, partition="development" if dev else "training")
                     for photo, dev in zip(photos, development, strict=True)])
    images = images.transpose(0, 3, 1, 2)
    return (images[~development], labels[~development]), (images[development], labels[development])


def inputs(parts):
    features, scores, labels, weights = [], [], [], []
    for x, old, truth in parts:
        desired = np.select((truth == 1, truth == 9), (0, 1), default=2)
        row_weight = np.zeros(len(truth))
        proportions = np.array([.23, .23, .54])
        proportions[np.bincount(desired, minlength=3) == 0] = 0
        proportions /= proportions.sum()
        for i, proportion in enumerate(proportions):
            subset = desired == i
            if proportion:
                row_weight[subset] = proportion/(subset.sum()*len(parts))
        features.append(x)
        scores.append(old)
        labels.append(desired)
        weights.append(row_weight)
    x = np.c_[np.concatenate(features).astype(np.float64)/127, np.ones(sum(map(len, labels)))]
    previous = np.concatenate(scores).astype(np.float64)
    target = np.concatenate(labels)
    other = previous[:, FIXED].max(1)
    mass = np.concatenate(weights)
    vehicle = np.flatnonzero(target != 2)
    own = target[vehicle]
    rival = 1-own
    previous_vehicles = previous[:, VEHICLES]
    pair_margin = previous_vehicles[vehicle, own]-previous_vehicles[vehicle, rival]
    hard = np.abs(pair_margin) <= 6
    # Already confused vehicles receive emphasis even if the wrong vehicle wins clearly.
    hard |= (pair_margin < 0) & (previous_vehicles[vehicle, rival] >= other[vehicle])
    row = np.arange(len(x))
    compressed = np.c_[previous_vehicles, other]
    own_old = compressed[row, target]
    compressed[row, target] = -129
    prior_margin = own_old-compressed.max(1)
    return (x, target, other, mass, vehicle[hard], own[hard], rival[hard],
            np.clip(prior_margin, 0, 4))


def objective(flat, anchor, data, ridge, emphasis):
    x, target, fixed, weight, hard, own, rival, prior_margin = data
    theta = flat.reshape(anchor.shape)
    scores = np.c_[x @ theta.T, fixed]/TEMPERATURE
    row = np.arange(len(target))
    probability = softmax(scores, axis=1)
    difference = np.logaddexp(np.logaddexp(scores[:, 0], scores[:, 1]), scores[:, 2]) - scores[row, target]
    probability[row, target] -= 1
    derivative = weight[:, None]*probability
    value = weight @ difference

    gap = scores[hard, rival] - scores[hard, own] + 2/TEMPERATURE
    pair_weight = emphasis * weight[hard]
    value += pair_weight @ np.logaddexp(0, gap)
    change = pair_weight * expit(gap)
    derivative[hard, rival] += change
    derivative[hard, own] -= change

    correct = scores[row, target].copy()
    scores[row, target] = -np.inf
    nearest = scores.argmax(1)
    shortfall = np.maximum(0, scores[row, nearest]-correct+prior_margin/TEMPERATURE)
    protected = .7 * weight * (prior_margin > 0)
    value += protected @ (shortfall*shortfall)
    change = 2 * protected * shortfall
    derivative[row, nearest] += change
    derivative[row, target] -= change

    delta = theta-anchor
    strength = ridge/delta.size
    value += strength*np.sum(delta*delta)
    gradient = derivative[:, :2].T @ x / TEMPERATURE + 2*strength*delta
    return value, gradient.ravel()


def summarize(parts, head):
    rows = {}
    weights, bias, multiplier, shift = head
    for name, (features, old, truth) in zip(DOMAINS, parts, strict=True):
        scores = old.copy()
        dot = features.astype(np.int64) @ weights[list(VEHICLES)].astype(np.int64).T
        scores[:, VEHICLES] = requant_int8(dot+bias[list(VEHICLES)], multiplier[list(VEHICLES)], shift, 0)
        right = scores.argmax(1) == truth
        for group, label in GROUPS.items():
            subset = np.ones(len(truth), dtype=bool) if label is None else truth == label
            rows.update({f"{name}_{group}": int(right[subset].sum()), f"{name}_{group}_n": int(subset.sum())})
    return rows


def gain(row, start, group, sources):
    changes = []
    for source in sources:
        key = f"{source}_{group}"
        if row[key+"_n"]:
            changes.append((row[key]-start[key])/row[key+"_n"])
    return np.asarray(changes)


def ranking(row, start):
    overall = gain(row, start, "all", DOMAINS[:-1])
    truck = gain(row, start, "truck", ("cifar102", "nico", "open"))
    car = gain(row, start, "car", ("cifar102", "nico", "open"))
    return float(.4*overall.min()+.5*overall.mean()+.28*truck.mean()+.20*car.mean()
                 +.10*min(truck.min(), car.min()))


def train(name, source, train_parts, development, out):
    model = read_bundle(source)
    _, head = model
    data = inputs(extract(model, train_parts))
    measured = []
    validation = extract(model, development)
    original = summarize(validation, head)
    anchor = decode(head, classes=VEHICLES)
    print(name, "samples", len(data[0]), "difficult vehicle samples", len(data[4]), flush=True)
    for mode, emphasis in (("ordinary", 0.), ("hard", 1.65)):
        trials = []
        for ridge in (.012, .045, .14):
            solve = partial(objective, anchor=anchor, data=data, ridge=ridge, emphasis=emphasis)
            fitted = minimize(solve, anchor.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 55})
            for fraction in (.35, .65, 1.):
                adapted = anchor+fraction*(fitted.x.reshape(anchor.shape)-anchor)
                edited = encode(adapted, head, classes=VEHICLES)
                record = summarize(validation, edited)
                trials.append((dict(start=name, mode=mode, ridge=ridge, fraction=fraction,
                                    development_score=ranking(record, original), **record), edited))
        winner, chosen = max(trials, key=lambda entry: entry[0]["development_score"])
        export(out/f"{name}_{mode}", source, chosen)
        measured += [row for row, _ in trials]
        print(name, mode, winner["ridge"], winner["fraction"], winner["development_score"], flush=True)
    return [dict(start=name, mode="original", ridge=0., fraction=0., development_score=0., **original), *measured]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev",
                 "context-train", "context-dev", "open", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--outdoor", type=Path, default=ROOT/"03_实验与结果/results/bench/image_context_20261205/outdoor_weights")
    parser.add_argument("--retain", type=Path, default=ROOT/"03_实验与结果/results/bench/image_subject_scale_20261205/weights/retain")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base_train, base_dev = load_parts(args)
    open_train, open_dev = partitions(args.open, args.out/"open_partition.csv")
    training = (*base_train, raw_images(args.context_train), open_train)
    validation = (*base_dev, raw_images(args.context_dev), open_dev)
    with threadpool_limits(limits=4, user_api="blas"):
        rows = []
        for name in ("outdoor", "retain"):
            rows += train(name, getattr(args, name), training, validation, args.out)
        table(args.out/"development.csv", rows)


if __name__ == "__main__":
    main()
