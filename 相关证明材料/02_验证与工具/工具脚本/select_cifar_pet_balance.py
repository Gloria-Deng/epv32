"""Mix the pet-pair and common-pet weight changes separately in INT8."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import PETS, decode, encode, export


PAIRS = ("total", "cat", "dog", "car", "truck", "other")


def evaluate(source, features, scores, labels, head, original):
    weights, bias, multiplier, shift = head
    cats_and_dogs = list(PETS)
    sums = features @ weights[cats_and_dogs].astype(np.int64).T + bias[cats_and_dogs]
    scores = scores.copy()
    scores[:, cats_and_dogs] = requant_int8(sums, multiplier[cats_and_dogs], shift, 0)
    result = scores.argmax(1) == labels
    measures = {}
    groups = (np.ones(len(labels), dtype=bool), *(labels == i for i in (*PETS, 1, 9)), ~np.isin(labels, PETS))
    for name, indices in zip(PAIRS, groups, strict=True):
        after, before = int(result[indices].sum()), int(original[indices].sum())
        measures[f"{source}_{name}_correct"] = after
        measures[f"{source}_{name}_delta"] = after-before
        measures[f"{source}_{name}_count"] = int(indices.sum())
    return measures


def priority(row):
    def change(group):
        return np.array([row[f"{name}_{group}_delta"]/row[f"{name}_{group}_count"] for name in SOURCES])

    total, cat, dog, car, truck, other = map(change, PAIRS)

    eligible = (car.mean() >= 0 and truck.mean() >= 0 and other.min() >= -.01
                and min(cat.mean(), dog.mean()) >= 0)
    score = total.mean() + .4*total.min() + .15*(cat.mean()+dog.mean())
    return eligible, float(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    parser.add_argument("--joint", type=Path, default=ROOT/"03_实验与结果/results/bench/image_pet_rows_20261205/selected")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, validation = load_parts(args)
    model = read_bundle(args.base)
    _, original = model
    _, previous_joint = read_bundle(args.joint)
    base = decode(original)
    delta = decode(previous_joint)-base
    common = delta.mean(0)
    difference = delta-common
    with threadpool_limits(limits=4, user_api="blas"):
        dev = [(features.astype(np.int64), scores, label, scores.argmax(1) == label)
               for features, scores, label in extract(model, validation)]
    rows = []
    for together, apart, offset in product((-.1, 0., .15, .3, .45, .6, .8, 1.),
                                            (0., .25, .5, .75, 1., 1.25), (-1., 0., 1.)):
        revised = base + together*common + apart*difference
        revised[:, -1] += offset
        if (together, apart, offset) == (0., 0., 0.):
            head = original
        elif (together, apart, offset) == (1., 1., 0.):
            head = previous_joint
        else:
            head = encode(revised, original)
        row = {"common": together, "difference": apart, "bias": offset}
        for source, inputs in zip(SOURCES, dev, strict=True):
            row.update(evaluate(source, *inputs[:3], head, inputs[3]))
        row["eligible"], row["selection_score"] = priority(row)
        rows.append((row, head))
    rows.sort(key=lambda entry: (entry[0]["eligible"], entry[0]["selection_score"]), reverse=True)
    choice, head = rows[0]
    table(args.out/"development.csv", [row for row, _ in rows])
    export(args.out/"selected", args.base, head)
    print({k: v for k, v in choice.items() if k in ("common", "difference", "bias", "selection_score", "eligible")})


if __name__ == "__main__":
    main()
