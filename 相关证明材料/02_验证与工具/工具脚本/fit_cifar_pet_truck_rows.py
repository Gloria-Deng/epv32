"""Fit cat/dog/truck INT8 rows while freezing and protecting the automobile row."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from eval_cifar_flip import CLASSES
from train_cifar_cat_row import SOURCES, extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export


ACTIVE = (3, 5, 9)
CAR = 1
FIXED = tuple(i for i in range(10) if i not in ACTIVE)
TEMPERATURE = 6.0


def arrange(parts, source_weights):
    features, baseline, truth, mass = [], [], [], []
    for source_index, (vectors, scores, labels) in enumerate(parts):
        features.append(vectors)
        baseline.append(scores.astype(np.float64))
        truth.append(labels)
        mass.append(np.full(len(labels), source_weights[source_index] / len(labels)))
    x = np.c_[np.concatenate(features).astype(np.float64) / 127,
              np.ones(sum(map(len, truth)))]
    baseline = np.concatenate(baseline)
    truth = np.concatenate(truth)
    mass = np.concatenate(mass)
    lookup = np.full(10, len(ACTIVE))
    lookup[list(ACTIVE)] = np.arange(len(ACTIVE))
    target = lookup[truth]
    other = baseline[:, FIXED].max(1)
    old_best = baseline.argmax(1)
    correct = old_best == truth
    rival = baseline.copy()
    rival[np.arange(len(truth)), truth] = -129
    rival_index = rival.argmax(1)
    old_margin = baseline[np.arange(len(truth)), truth] - baseline[np.arange(len(truth)), rival_index]
    preserve = np.minimum(5, old_margin) - 1
    keep = correct * mass * np.where(truth == CAR, 8.0,
                                     np.where(np.isin(truth, FIXED), 3.0, 1.5))
    keep *= 10 / (10 + np.maximum(0, old_margin))
    difficult = np.isin(truth, ACTIVE) & (~correct | (old_margin < 4))
    return x, truth, baseline, target, other, mass, difficult, rival_index, keep, preserve


def objective(flat, anchor, data, emphasis, retention, ridge, pair_margin, fixed_margin, truck_margin):
    x, truth, baseline, target, other, mass, difficult, rival_index, keep, preserve = data
    theta = flat.reshape(anchor.shape)
    values = x @ theta.T
    logits = np.column_stack((values, other)) / TEMPERATURE
    if 3 in ACTIVE and 5 in ACTIVE:
        logits[truth == 3, ACTIVE.index(5)] += pair_margin / TEMPERATURE
        logits[truth == 5, ACTIVE.index(3)] += pair_margin / TEMPERATURE
    if 9 in ACTIVE:
        logits[truth == 9, len(ACTIVE)] += truck_margin / TEMPERATURE
    protected = np.isin(truth, FIXED) & (baseline.argmax(1) == truth)
    logits[protected, :len(ACTIVE)] += fixed_margin / TEMPERATURE
    normal = logsumexp(logits, axis=1)
    rows = np.arange(len(x))
    weight = mass * (1 + emphasis * difficult)
    loss = weight @ (normal - logits[rows, target])
    errors = np.exp(logits - normal[:, None])
    errors[rows, target] -= 1
    delta_scores = errors[:, :len(ACTIVE)] * (weight[:, None] / TEMPERATURE)
    if retention:
        updated = baseline.copy()
        updated[:, ACTIVE] = values
        margin = updated[np.arange(len(x)), truth] - updated[np.arange(len(x)), rival_index]
        violation = np.maximum(0, preserve - margin)
        penalty = retention * keep * violation / TEMPERATURE**2
        loss += .5 * penalty @ violation
        for i, label in enumerate(ACTIVE):
            delta_scores[:, i] += penalty * ((rival_index == label).astype(float) - (truth == label))
    delta = theta - anchor
    scale = ridge / delta.size
    loss += scale * np.sum(delta**2)
    gradient = delta_scores.T @ x + 2 * scale * delta
    return loss, gradient.ravel()


def measure(parts, head, reference):
    weights, bias, multiplier, shift = head
    result = {}
    for source, (features, old, truth), before in zip(SOURCES, parts, reference, strict=True):
        updated = old.copy()
        sums = features.astype(np.int64) @ weights[list(ACTIVE)].astype(np.int64).T + bias[list(ACTIVE)]
        updated[:, list(ACTIVE)] = requant_int8(sums, multiplier[list(ACTIVE)], shift, 0)
        correct = updated.argmax(1) == truth
        for label, category in enumerate(CLASSES):
            take = truth == label
            if not take.any():
                continue
            key = f"{source}_{category}"
            result[key] = int(correct[take].sum())
            result[key + "_n"] = int(take.sum())
            result[key + "_delta"] = result[key] - int(before[take].sum())
        result[f"{source}_all"] = int(correct.sum())
        result[f"{source}_all_n"] = len(truth)
        result[f"{source}_all_delta"] = result[f"{source}_all"] - int(before.sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path, help="optional cat/dog/truck head to start from; car row is always reset to base")
    parser.add_argument("--source-weight", type=float, nargs=4, default=(.40, .30, .15, .15))
    parser.add_argument("--active", type=int, nargs="+", choices=(3, 5, 9), default=(3, 5, 9),
                        help="rows to optimize; car is always frozen")
    args = parser.parse_args()
    global ACTIVE, FIXED
    ACTIVE = tuple(args.active)
    FIXED = tuple(i for i in range(10) if i not in ACTIVE)
    args.out.mkdir(parents=True, exist_ok=True)
    training, validation = load_parts(args)
    model = read_bundle(args.base)
    _, original = model
    with threadpool_limits(limits=4, user_api="blas"):
        examples = extract(model, training)
        development = [(features.astype(np.int64), scores, truth)
                       for features, scores, truth in extract(model, validation)]
        good = [truth == scores.argmax(1) for _, scores, truth in development]
        original_row = measure(development, original, good)
        start_head = read_bundle(args.start)[1] if args.start else original
        weights, bias, multiplier, shift = start_head
        weights, bias, multiplier = weights.copy(), bias.copy(), multiplier.copy()
        weights[CAR], bias[CAR], multiplier[CAR] = original[0][CAR], original[1][CAR], original[2][CAR]
        start_head = weights, bias, multiplier, shift
        start_row = measure(development, start_head, good)
        dataset = arrange(examples, args.source_weight)
        anchor = decode(start_head, ACTIVE)
        rows = [("original", original_row, original), ("start", start_row, start_head)]
        configs = (
            (0., 0., .025, 0., 0., 0.),
            (0., .5, .025, 0., 0., 0.),
            (1., .5, .025, 0., 0., 0.),
            (1., 1., .025, 0., 0., 0.),
            (2., 1., .025, 0., 0., 0.),
            (1., 1., .012, 3., 0., 0.),
            (2., 1.5, .012, 3., 4., 2.),
            (2., 2., .006, 3., 6., 2.),
            (3., 2.5, .006, 6., 8., 4.),
        )
        for config in configs:
            emphasis, retention, ridge, pair_margin, fixed_margin, truck_margin = config
            solve = partial(objective, anchor=anchor, data=dataset, emphasis=emphasis,
                            retention=retention, ridge=ridge, pair_margin=pair_margin,
                            fixed_margin=fixed_margin, truck_margin=truck_margin)
            fitted = minimize(solve, anchor.ravel(), method="L-BFGS-B", jac=True,
                              options={"maxiter": 100})
            if not np.isfinite(fitted.fun):
                raise ValueError("Non-finite row fit")
            delta = fitted.x.reshape(anchor.shape) - anchor
            for amount in (.25, .5, .75, 1.):
                name = "e%g_r%g_l%g_p%g_f%g_t%g_a%g" % (*config, amount)
                head = encode(anchor + amount * delta, original, ACTIVE)
                rows.append((name, measure(development, head, good), head))
            print(config, flush=True)

    evaluated = []
    (args.out / "passing").mkdir(parents=True, exist_ok=True)
    for name, row, head in rows:
        total_ok = all(row[f"{source}_all"] >= original_row[f"{source}_all"] for source in SOURCES)
        car_ok = all(row[f"{source}_automobile"] >= original_row[f"{source}_automobile"] for source in SOURCES)
        target_ok = all(row[f"{source}_{CLASSES[label]}"] >= original_row[f"{source}_{CLASSES[label]}"]
                        for source in SOURCES for label in (3, 5))
        target_ok &= row["coco_truck"] >= original_row["coco_truck"]
        truck_gain = row["cifar102_truck"] - original_row["cifar102_truck"]
        passed = total_ok and car_ok and target_ok and truck_gain > 0
        row = dict(candidate=name, passes=passed, truck_gain=truck_gain, car_ok=car_ok, **row)
        target_gain = sum(row[f"{source}_{CLASSES[label]}_delta"]
                          for source in SOURCES for label in ACTIVE)
        source_ok = sum(row[f"{source}_all"] >= original_row[f"{source}_all"] for source in SOURCES)
        car_ok_count = sum(row[f"{source}_automobile"] >= original_row[f"{source}_automobile"]
                           for source in SOURCES)
        worst_total = min(row[f"{source}_all_delta"] / row[f"{source}_all_n"] for source in SOURCES)
        row["rank"] = (passed, source_ok, car_ok_count, truck_gain, target_ok, target_gain,
                       worst_total, sum(row[f"{source}_all_delta"] for source in SOURCES))
        if passed:
            export(args.out / "passing" / name, args.base, head)
        evaluated.append((row, head))
    evaluated.sort(key=lambda item: item[0]["rank"], reverse=True)
    chosen, head = evaluated[0]
    if any(not np.array_equal(a[CAR], b[CAR]) for a, b in zip(head[:3], original[:3], strict=True)):
        raise ValueError("Automobile row changed")
    export(args.out / ("selected" if chosen["passes"] else "best_constrained"), args.base, head)
    table(args.out / "development.csv", [row for row, _ in evaluated])
    selection = dict(choice=chosen, base=original_row,
                     criterion="car row frozen; source totals, automobile, cat/dog non-decreasing; COCO truck non-decreasing; CIFAR-10.2 truck strictly higher",
                     exported="selected" if chosen["passes"] else "best_constrained")
    (args.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", chosen["candidate"], chosen["passes"], chosen["rank"], flush=True)


if __name__ == "__main__":
    main()
