"""Refit four quantized animal rows with hard examples and a retention loss."""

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
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import CLASSES
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export


ANIMALS = (3, 5, 6, 7)
OTHERS = tuple(index for index in range(10) if index not in ANIMALS)
VEHICLES = (1, 9)
TEMPERATURE = 6.0


def arrange(parts):
    features, scores, labels, weights = [], [], [], []
    for vectors, row, truth in parts:
        features.append(vectors)
        scores.append(row)
        labels.append(truth)
        weights.append(np.full(len(truth), 1 / (len(parts) * len(truth))))
    vectors = np.concatenate(features).astype(np.float64) / 127
    x = np.c_[vectors, np.ones(len(vectors))]
    baseline = np.concatenate(scores).astype(np.float64)
    y = np.concatenate(labels)
    mass = np.concatenate(weights)
    indices = np.arange(len(x))


    old_best = baseline.argmax(1)
    animal_truth = np.isin(y, ANIMALS)
    correct = y == old_best
    fixed_winner = np.asarray(OTHERS)[baseline[:, OTHERS].argmax(1)]
    animal_rival = baseline[:, ANIMALS].copy()
    animal_rival[y[:, None] == ANIMALS] = -129
    rival = np.asarray(ANIMALS)[animal_rival.argmax(1)]
    fixed_is_rival = animal_truth & (baseline[indices, fixed_winner] > baseline[indices, rival])
    rival[fixed_is_rival] = fixed_winner[fixed_is_rival]
    old_margin = baseline[indices, y]-baseline[indices, rival]
    keep = correct*mass*np.where(np.isin(y, VEHICLES), 3.0, np.where(animal_truth, 1.0, 1.6))
    keep *= 10 / (10 + np.maximum(0, old_margin))
    preserve = np.minimum(5, old_margin)-1.0

    other_score = baseline[:, OTHERS].max(1)
    lookup = np.full(10, len(ANIMALS))
    lookup[list(ANIMALS)] = np.arange(len(ANIMALS))
    target = lookup[y]
    threat = np.maximum(animal_rival.max(1), other_score)
    difficult = animal_truth & (threat >= baseline[indices, y]-4)
    return x, y, baseline, target, other_score, mass, difficult, rival, keep, preserve


def objective(flat, anchor, data, emphasis, retention, ridge):
    x, truth, baseline, target, other, mass, difficult, rival, keep, preserve = data
    theta = flat.reshape(anchor.shape)
    values = x @ theta.T
    logits = np.column_stack((values, other)) / TEMPERATURE
    normal = logsumexp(logits, axis=1)
    indices = np.arange(len(x))
    weight = mass * (1 + emphasis*difficult)
    loss = weight @ (normal-logits[indices, target])
    errors = np.exp(logits-normal[:, None])
    errors[indices, target] -= 1
    delta_scores = errors[:, :len(ANIMALS)] * (weight[:, None]/TEMPERATURE)

    if retention:
        scores = baseline.copy()
        scores[:, ANIMALS] = values
        margin = scores[indices, truth]-scores[indices, rival]
        violation = np.maximum(0, preserve-margin)
        penalty = retention * keep * violation / (TEMPERATURE**2)
        loss += .5 * (penalty @ violation)
        for i, label in enumerate(ANIMALS):
            delta_scores[:, i] += penalty*((rival == label).astype(float)-(truth == label))

    delta = theta-anchor
    scale = ridge/delta.size
    loss += scale*np.sum(delta**2)
    grad = delta_scores.T @ x + 2*scale*delta
    return loss, grad.ravel()


def measure(parts, head, reference, sources):
    weights, bias, multiplier, shift = head
    result = {}
    for name, (features, old, actual), before in zip(sources, parts, reference, strict=True):
        updated = old.copy()
        rows = list(ANIMALS)
        sums = features @ weights[rows].astype(np.int64).T + bias[rows]
        updated[:, ANIMALS] = requant_int8(sums, multiplier[rows], shift, 0)
        correct = actual == updated.argmax(1)
        result[f"{name}_corrected"] = int((correct & ~before).sum())
        result[f"{name}_regressed"] = int((before & ~correct).sum())
        by_class = ((cls, actual == i) for i, cls in enumerate(CLASSES))
        for group, mask in (("all", np.ones(len(actual), dtype=bool)), *by_class):
            key = f"{name}_{group}"
            result[key+"_n"] = int(mask.sum())
            result[key] = int(correct[mask].sum())
            result[key+"_delta"] = result[key] - int(before[mask].sum())
    return result


def ranking(record, sources):
    def rates(groups):
        return np.array([
            sum(record[f"{name}_{group}_delta"] for group in groups)
            / sum(record[f"{name}_{group}_n"] for group in groups)
            for name in sources if sum(record[f"{name}_{group}_n"] for group in groups)
        ])

    overall = rates(("all",))
    pet = rates(("cat", "dog"))
    other = rates(("frog", "horse"))
    vehicles = rates(("automobile", "truck"))
    focus = tuple(rates((CLASSES[i],)).mean() for i in ANIMALS)

    value = (overall.mean()+.2*overall.min()+.15*(pet.mean()+other.mean())
             +.25*min(focus)+.35*(vehicles.mean()+.5*vehicles.min()))
    return float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev",
                 "cifarnet-train", "cifarnet-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, dev = load_parts(args)
    train = (*train, raw_images(args.cifarnet_train))
    dev = (*dev, raw_images(args.cifarnet_dev))
    model = read_bundle(args.base)
    _, original = model
    anchor = decode(original, ANIMALS)
    sources = (*SOURCES, "cifarnet_train_dev")
    started = perf_counter()
    with threadpool_limits(limits=4, user_api="blas"):
        compiled = arrange(extract(model, train))
        development = [(features.astype(np.int64), scores, truth) for features, scores, truth in extract(model, dev)]
        good = [truth == scores.argmax(1) for _, scores, truth in development]
        rows = [("original", measure(development, original, good, sources), original)]
        for emphasis, retention, ridge in (
            (0., 0., .025), (0., .35, .025), (1., .35, .025), (2., .35, .025),
            (1., 1., .025), (2., 1., .025), (2., 2., .012), (4., 2., .012),
        ):
            solve = partial(objective, anchor=anchor, data=compiled, emphasis=emphasis, retention=retention, ridge=ridge)
            fit = minimize(solve, anchor.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 80})
            delta = fit.x.reshape(anchor.shape)-anchor
            prefix = f"hard{emphasis:g}_keep{retention:g}_ridge{ridge:g}"
            for ratio in (.25, .5, .75, 1.):
                for common in (-1., 0., 1.):
                    points = anchor + ratio*delta
                    points[:, -1] += common
                    candidate = encode(points, original, ANIMALS)
                    name = f"{prefix}_mix{ratio:g}_offset{common:g}"
                    rows.append((name, measure(development, candidate, good, sources), candidate))
            print(prefix, int(perf_counter()-started), "s", flush=True)
    chosen = sorted(rows, key=lambda row: ranking(row[1], sources), reverse=True)
    table(args.out/"development.csv", [
        {"candidate": name, **record, "development_score": ranking(record, sources)}
        for name, record, _ in chosen
    ])
    name, result, candidate = chosen[0]
    export(args.out/"selected", args.base, candidate)
    print("selected", name, ranking(result, sources), flush=True)


if __name__ == "__main__":
    main()
