"""Fit quantized pairwise decisions without changing which classes can rank first."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import partial
from itertools import combinations, product
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images, table
from train_cifar_animal_rows import ANIMALS, ranking, TEMPERATURE
from train_cifar_cat_row import ROOT, SOURCES, extract, load_parts
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode
from eval_cifar_flip import CLASSES


def first_two(scores):
    options = np.argsort(-scores.astype(np.int16), axis=1, kind="stable")[:, :2]
    difference = np.take_along_axis(scores.astype(np.int16), options, axis=1)
    return options, difference[:, 0]-difference[:, 1]


def observations(parts, pair, focus):
    x, targets, masses = [], [], []
    for pooled, labels, first, second, gap in parts:
        family = np.isin(labels, pair)
        if not (np.any(labels == pair[0]) and np.any(labels == pair[1])):
            continue
        active = np.isin(first, pair) & np.isin(second, pair) & (gap <= 10) & (gap > 0)
        group = labels[family] == pair[1]
        emphasis = 1 + focus*active[family]
        mass = emphasis.astype(np.float64)
        for cls in (group, ~group):
            mass[cls] /= 2*mass[cls].sum()
        x.append(pooled[family]/127.)
        targets.append(group)
        masses.append(mass)
    features = np.concatenate(x)
    return np.c_[features, np.ones(len(features))], np.concatenate(targets), np.concatenate(masses)/len(x)


def loss(theta, anchor, train, ridge):
    x, target, mass = train
    logits = x @ theta / TEMPERATURE
    delta = theta-anchor
    scale = ridge/len(theta)
    value = mass @ (np.logaddexp(0, logits)-target*logits)+scale*(delta@delta)
    gradient = x.T @ ((expit(logits)-target)*mass)/TEMPERATURE+2*scale*delta
    return value, gradient


def encode(theta):
    values = theta[:-1]/127
    scale = np.abs(values).max()/127
    return np.rint(values/scale).astype(np.int8), int(round(theta[-1]/scale)), scale


def stats(groups, changed, sources):
    result = {}
    for name, (_, labels, first, _, _), news in zip(sources, groups, changed, strict=True):
        before, after = labels == first, labels == news
        result[name+"_corrected"] = int((after & ~before).sum())
        result[name+"_regressed"] = int((before & ~after).sum())
        for i, cls in enumerate((*CLASSES, "all")):
            keep = labels == i if i < len(CLASSES) else np.ones(len(labels), dtype=bool)
            key = f"{name}_{cls}"
            result[key+"_n"] = int(keep.sum())
            result[key] = int(after[keep].sum())
            result[key+"_delta"] = result[key] - int(before[keep].sum())
    return result


def provision(parts):
    prepared = []
    for pooled, scores, labels in parts:
        options, distance = first_two(scores)
        prepared.append((pooled.astype(np.int32), labels, options[:, 0], options[:, 1], distance))
    return prepared


def decide(part, pair, vote, margins, lower, upper):
    _, _, first, second, gap = part
    eligible = np.isin(first, pair) & np.isin(second, pair) & (gap > 0) & (gap <= margins)
    swap = eligible & (((first == pair[0]) & (vote > upper)) | ((first == pair[1]) & (vote < -lower)))
    return np.where(swap, second, first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev",
                 "cifarnet-train", "cifarnet-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = list(combinations(ANIMALS, 2))
    train, dev = load_parts(args)
    train = (*train, raw_images(args.cifarnet_train))
    dev = (*dev, raw_images(args.cifarnet_dev))
    model = read_bundle(args.base)
    _, original = model
    anchor = decode(original, ANIMALS)
    reference = dict(zip(ANIMALS, anchor, strict=True))
    sources = (*SOURCES, "cifarnet_train_dev")
    with threadpool_limits(limits=4, user_api="blas"):
        training = provision(extract(model, train))
        ready = provision(extract(model, dev))
        rows, selected = [], []
        for pair in pairs:
            initial = reference[pair[1]]-reference[pair[0]]
            candidates = [(initial, "original_difference")]
            for focus in (0., 6., 18.):
                examples = observations(training, pair, focus)
                for ridge in (.008, .035):
                    objective = partial(loss, anchor=initial, train=examples, ridge=ridge)
                    learned = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 100})
                    candidates.append((learned.x, f"hard{focus:g}_ridge{ridge:g}"))
            pair_rows = []
            for theta, name in candidates:
                weights, bias, scale = encode(theta)
                votes = [part[0] @ weights.astype(np.int32)+bias for part in ready]
                for margin, low, high in product((3, 6, 12), (0., 1.5, 3.), (0., 1.5, 3.)):
                    lower, upper = round(low/scale), round(high/scale)
                    after = [decide(part, pair, vote, margin, lower, upper)
                             for part, vote in zip(ready, votes, strict=True)]
                    info = stats(ready, after, sources)
                    info["selection_score"] = ranking(info, sources)
                    row = dict(pair="/".join(CLASSES[i] for i in pair), method=name, margin=margin,
                               lower=low, upper=high, **info)
                    pair_rows.append((row, weights, bias, lower, upper))
            ordered = sorted(pair_rows, key=lambda item: item[0]["selection_score"], reverse=True)
            top, weights, bias, lower, upper = ordered[0]
            gains = sum(top[f"{source}_all_delta"] for source in sources)
            if top["selection_score"] > 0 and gains >= 2:
                selected.append((pair, weights, bias, top["margin"], lower, upper))
                top["used"] = True
                print(top["pair"], top["method"], top["margin"], top["selection_score"], gains, flush=True)
            for row, *_ in ordered:
                row["used"] = row.get("used", False)
                rows.append(row)
    table(args.out/"pair_development.csv", rows)
    print("selected", [pair for pair, *_ in selected], flush=True)
    if not selected:
        return
    out = args.out/"selected"
    out.mkdir(exist_ok=True)
    with np.load(args.base/"cifar_quadrants.npz") as data:
        original = {key: data[key] for key in data.files}
    pair, weight, bias, margin, lower, upper = zip(*selected, strict=True)
    np.savez(out/"cifar_quadrants.npz", **original, animal_pairs=np.asarray(pair, dtype=np.uint8),
             pair_weights=np.stack(weight), pair_bias=np.asarray(bias, dtype=np.int32),
             pair_margin=np.asarray(margin, dtype=np.int32), pair_lower=np.asarray(lower, dtype=np.int32),
             pair_upper=np.asarray(upper, dtype=np.int32))
    copyfile(args.base/"cifar_int8.h", out/"cifar_int8.h")


if __name__ == "__main__":
    main()
