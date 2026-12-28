"""Choose when to let two trained pet scores amend a 10-class decision."""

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
from shutil import copyfile

import numpy as np
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle


PETS = (3, 5)
ANIMALS = (2, 4, 6, 7)


def groups(features, original, labels, pair):
    weights, bias, multipliers, shift = pair
    updated = requant_int8(features.astype(np.int64) @ weights.T.astype(np.int64) + bias,
                           multipliers, shift, 0).astype(np.int16)
    first = original.argmax(1)
    predicted = np.asarray(PETS)[updated.argmax(1)]
    first_score = original.max(1).astype(np.int16)
    distance = first_score-original[:, PETS].max(1)
    advantage = updated.max(1)-first_score
    separation = np.abs(updated[:, 1]-updated[:, 0])
    return labels, first, predicted, distance, advantage, separation


def evaluate(data, labels, distance, lead, separation):
    truth, first, pet, gap, advantage, between = data
    eligible = np.isin(first, labels) & (gap <= distance)
    replace = eligible & (advantage > lead) & (between >= separation)
    updated = np.where(replace, pet, first)
    before, after = first == truth, updated == truth
    return (len(before), int(eligible.sum()), int(replace.sum()),
            int((after & ~before).sum()), int((before & ~after).sum()),
            int(((truth == PETS[0]) & after & ~before).sum()), int(((truth == PETS[1]) & after & ~before).sum()))


def rank(results):
    gains = [corrected-regressed for _, _, _, corrected, regressed, _, _ in results]
    rates = [gain/result[0] for gain, result in zip(gains, results, strict=True)]
    return min(gains) >= 0, float(np.mean(rates) + .25*min(rates)), sum(gains)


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
    _, head = model
    _, new_head = read_bundle(args.joint)
    pair = (*(array[list(PETS)] for array in new_head[:3]), new_head[3])
    with threadpool_limits(limits=4, user_api="blas"):
        data = [groups(*part, pair) for part in extract(model, validation)]
    rows = []
    for mask, distance, lead, separation in product(range(1, 1 << len(ANIMALS)),
                                                     (2, 4, 6, 8, 12), (0, 2, 4, 6, 8), (0, 2, 4)):
        labels = tuple(label for i, label in enumerate(ANIMALS) if mask & (1 << i))
        results = [evaluate(part, labels, distance, lead, separation) for part in data]
        stable, score, gain = rank(results)
        row = dict(labels="/".join(map(str, labels)), distance=distance, lead=lead, separation=separation,
                   all_sources_nonnegative=stable, selection_score=score, total_gain=gain)
        summary = ("count", "invoked", "changed", "corrected", "regressed", "cat_added", "dog_added")
        for name, result in zip(SOURCES, results, strict=True):
            row.update((f"{name}_{metric}", value) for metric, value in zip(summary, result, strict=True))
        rows.append((row, labels))
    rows.sort(key=lambda entry: (entry[0]["all_sources_nonnegative"], entry[0]["selection_score"]), reverse=True)
    choice, labels = rows[0]
    table(args.out/"development.csv", [row for row, _ in rows])
    print(choice)
    if choice["total_gain"] <= 0 or not choice["all_sources_nonnegative"]:
        return
    original = dict(zip(("weights", "bias", "multiplier", "shift"), head, strict=True))
    out = args.out/"selected"
    out.mkdir(exist_ok=True)
    np.savez(out/"cifar_quadrants.npz", **original, pet_weights=pair[0], pet_bias=pair[1],
             pet_multiplier=pair[2], pet_shift=np.int32(pair[3]), pet_sources=np.int32(sum(1 << i for i in labels)),
             pet_distance=np.int32(choice["distance"]), pet_lead=np.int32(choice["lead"]),
             pet_separation=np.int32(choice["separation"]))
    copyfile(args.base/"cifar_int8.h", out/"cifar_int8.h")


if __name__ == "__main__":
    main()
