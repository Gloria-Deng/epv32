"""Fit a conditional cat–dog decision on quadrant and central features."""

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

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode
from tools.cifar_quadrants import CAT, DOG


TEMPERATURE = 5.
NON_PETS = (0, 1, 2, 4, 6, 7, 8, 9)


def pet_candidates(scores, margin):
    pets = scores[:, [CAT, DOG]].astype(np.int16)
    gap = np.abs(pets[:, 0] - pets[:, 1])
    return (gap > 0) & (gap <= margin) & (pets.max(axis=1) > scores[:, NON_PETS].max(axis=1))


def refine_pet_scores(pooled, scores, refiner):
    weights, bias, margin, confidence = refiner
    candidates = np.flatnonzero(pet_candidates(scores, margin))
    votes = pooled[candidates].astype(np.int32) @ weights.astype(np.int32) + bias
    first_is_dog = scores[candidates, DOG] > scores[candidates, CAT]
    switches = candidates[((votes > confidence) & ~first_is_dog) | ((votes < -confidence) & first_is_dog)]
    scores[switches, CAT], scores[switches, DOG] = scores[switches, DOG], scores[switches, CAT]
    return scores


def training_data(parts, focus):
    features, labels, masses = [], [], []
    for inputs, scores, target in parts:
        pet = (target == CAT) | (target == DOG)
        mass = np.where(pet_candidates(scores, 15), focus, 1.)[pet]
        classes = target[pet] == DOG
        for group in (classes, ~classes):
            mass[group] /= mass[group].sum()*2*len(parts)
        features.append(inputs[pet])
        labels.append(classes)
        masses.append(mass)
    pooled = np.concatenate(features).astype(np.float64)/127
    return np.c_[pooled, np.ones(len(pooled))], np.concatenate(labels), np.concatenate(masses)


def loss(theta, anchor, train, ridge):
    inputs, target, mass = train
    logit = inputs @ theta / TEMPERATURE
    shift = theta-anchor
    penalty = ridge/len(theta)
    objective = mass @ (np.logaddexp(0, logit)-target*logit) + penalty*(shift@shift)
    gradient = inputs.T @ (mass*(expit(logit)-target))/TEMPERATURE + 2*penalty*shift
    return objective, gradient


def encode(theta, margin, confidence):
    coefficients = theta[:-1]/127
    unit = np.max(np.abs(coefficients))/127
    return (np.rint(coefficients/unit).astype(np.int8), round(theta[-1]/unit), margin, round(confidence/unit))


def assess(name, development, expert):
    record = {"candidate": name}
    all_rates, cat_rates, dog_rates = [], [], []
    for source, (pooled, scores, target) in zip(SOURCES, development, strict=True):
        previous = scores.argmax(1)
        updated = refine_pet_scores(pooled, scores.copy(), expert).argmax(1) if expert else previous
        eligible = int(pet_candidates(scores, expert[2]).sum()) if expert else 0
        record.update({f"{source}_eligible": eligible, f"{source}_changed": int((updated != previous).sum())})
        for key, mask, rates in (
            ("total", np.ones(len(target), dtype=bool), all_rates),
            ("cat", target == CAT, cat_rates), ("dog", target == DOG, dog_rates),
        ):
            before = int((target[mask] == previous[mask]).sum())
            after = int((target[mask] == updated[mask]).sum())
            record.update({f"{source}_{key}_before": before, f"{source}_{key}_after": after,
                           f"{source}_{key}_delta": after-before, f"{source}_{key}_n": int(mask.sum())})
            rates.append((after-before)/mask.sum())
    class_average = min(np.mean(cat_rates), np.mean(dog_rates))
    record["selection_score"] = float(np.mean(all_rates)+class_average/2+.2*min(all_rates))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    parser.add_argument("--joint", type=Path, default=ROOT/"03_实验与结果/results/bench/image_pet_rows_20261205/selected")
    parser.add_argument("--centre-peaks", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, validation = load_parts(args)
    base = read_bundle(args.base)
    _, joint_head = read_bundle(args.joint)
    cat, dog = decode(joint_head)
    anchor = dog-cat
    if args.centre_peaks:
        anchor = np.r_[anchor[:-1], np.zeros(16), anchor[-1]]
    with threadpool_limits(limits=4, user_api="blas"):
        examples = extract(base, train, args.centre_peaks)
        development = extract(base, validation, args.centre_peaks)
        rows = [(assess("original", development, None), None)]
        candidates = [("joint_difference", anchor)]
        for focus in (1., 4., 12., 28.):
            data = training_data(examples, focus)
            for ridge in (.04, .012, .004):
                optimize = partial(loss, anchor=anchor, train=data, ridge=ridge)
                fit = minimize(optimize, anchor, method="L-BFGS-B", jac=True, options={"maxiter": 120})
                candidates.append((f"focus{focus:g}_ridge{ridge:g}", fit.x))
        for name, theta in candidates:
            for margin in (6, 12, 24, 48):
                for confidence in (0., .5, 1., 1.5, 2.25, 3.):
                    expert = encode(theta, margin, confidence)
                    result = assess(f"{name}_margin{margin}_confidence{confidence:g}", development, expert)
                    rows.append((result, expert))
        rows.sort(key=lambda item: item[0]["selection_score"], reverse=True)
        table(args.out/"development.csv", [row for row, _ in rows])
        best, expert = next(item for item in rows if item[1] is not None)
        if best["selection_score"] <= 0:
            print("Retaining the original classifier, no improvement on development images")
            return
        weights, bias, margin, confidence = expert
        np.savez(args.out/"pet_experiment.npz", weights=weights, bias=bias, margin=margin, confidence=confidence)
        print(best["candidate"], best["selection_score"], "margin", expert[2], "integer confidence", expert[3])


if __name__ == "__main__":
    main()
