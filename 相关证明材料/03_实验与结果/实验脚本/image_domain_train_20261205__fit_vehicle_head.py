"""Fit only vehicle scores, starting from the existing CIFAR-10.2 network."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_vehicle_margin_20261205"))
from train_vehicle_rows import VEHICLES, inputs, objective
from train_domains import DOMAINS, GROUPS, VEHICLE, data_arguments, rank, split_data
from diagnose_cifar_transfer import table
from train_cifar_int8 import forward_int8, requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export
from tools.cifar_quadrants import quadrant_features


def score_columns(features, head, columns):
    weight, bias, multiplier, shift = head
    sums = features @ weight[columns].astype(np.int64).T + bias[columns]
    return requant_int8(sums, multiplier[columns], shift, 0)


def features(params, head, sources, road_zoom=None):
    result = {}
    for name, (x, labels) in sources.items():
        if name == "bdd" and road_zoom is not None:
            x = torch.cat((x, road_zoom))
            labels = labels.repeat(2)
        layers = (forward_int8(batch.numpy(), params, want_layers=True)[1]["l2"] for batch in x.split(256))
        pixels = np.concatenate([quadrant_features(layer, include_mean=True) for layer in layers]).astype(np.int64)
        result[name] = pixels, score_columns(pixels, head, slice(None)), labels.numpy()
    return result


def evaluate(parts, head):
    record = {}
    for source, (x, original, labels) in parts.items():
        scores = original.copy()
        scores[:, VEHICLES] = score_columns(x, head, list(VEHICLES))
        right = scores.argmax(1) == labels
        record.update({source: int(right.sum()), source+"_n": len(labels)})
        for name, label in GROUPS:
            use = labels == label
            record.update({f"{source}_{name}": int(right[use].sum()), f"{source}_{name}_n": int(use.sum())})
    return record


def weighted_sources(data, train, amounts):
    row_weights = np.concatenate([np.full(len(train[domain][2]), amount)
                                  for domain, amount in zip(DOMAINS, amounts, strict=True)])
    adjusted = list(data)
    adjusted[3] = data[3]*row_weights/sum(amounts)*len(amounts)
    return tuple(adjusted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_arguments(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    data, dev, _, expanded = split_data(args)
    params, head = read_bundle(VEHICLE)
    with threadpool_limits(limits=5, user_api="blas"):
        train = features(params, head, data, expanded)
        development = features(params, head, dev)
        prepared = inputs(train.values())
        anchor = decode(head, classes=VEHICLES)
        reference = evaluate(development, head)
        results = [(dict(cifar102_weight=0., bdd_weight=0., ridge=0., fraction=0., score=0., **reference), head)]
        for shift_weight, bdd_weight in ((5., 2.5), (4., 4.), (3., 6.)):
            weighted = weighted_sources(prepared, train, (1.4, shift_weight, .7, .8, .65, bdd_weight))
            for ridge in (.02, .12):
                solve = partial(objective, anchor=anchor, data=weighted, ridge=ridge, emphasis=.35)
                fitted = minimize(solve, anchor.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 60})
                delta = fitted.x.reshape(anchor.shape)-anchor
                for fraction in (.18, .35, .55, .80, 1.):
                    candidate = encode(anchor+fraction*delta, head, classes=VEHICLES)
                    row = evaluate(development, candidate)
                    results.append((dict(cifar102_weight=shift_weight, bdd_weight=bdd_weight, ridge=ridge,
                                         fraction=fraction, score=rank(row, reference), **row), candidate))

    def priority(item):
        row, _ = item
        return (row["cifar102"] >= reference["cifar102"], row["cifar102_truck"] >= reference["cifar102_truck"],
                row["score"])

    selected, learned = max(results, key=priority)
    table(args.out/"head_development.csv", [row for row, _ in results])
    table(args.out/"head_selected.csv", [selected])
    if selected["fraction"]:
        export(args.out/"small_head", VEHICLE, learned)
    print("Selected", {key: selected[key] for key in
                        ("cifar102_weight","bdd_weight","ridge","fraction","cifar102","cifar102_truck","bdd","bdd_truck")},
          "original", {key: reference[key] for key in ("cifar102","cifar102_truck","bdd","bdd_truck")}, flush=True)


if __name__ == "__main__":
    main()
