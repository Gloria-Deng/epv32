"""Calibrate integer classifier biases on development sets without changing their inference cost."""

import argparse

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from train_balanced import ROAD, VEHICLE, rank
from train_domains import GROUPS, data_arguments, evaluate, split_data
from fit_vehicle_head import features
from diagnose_cifar_transfer import table
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import export


MODELS = ("small_ordinary", "small_projected", "road_ordinary", "road_projected")
SHIFT_LIMIT = 5


def measure(accumulators, scale, shift, offsets):
    report = {}
    for domain, (acc, labels) in accumulators.items():
        estimated = requant_int8(acc+offsets, scale, shift, 0)
        correct = estimated.argmax(1) == labels
        report.update({domain: int(correct.sum()), domain+"_n": len(labels)})
        for tag, label in GROUPS:
            use = labels == label
            report.update({f"{domain}_{tag}": int(correct[use].sum()), f"{domain}_{tag}_n": int(use.sum())})
    return report


def choose(name, source, dev, targets):
    params, head = read_bundle(source)
    weights, bias, multiplier, shift = head
    accumulators = {
        domain: (pooled @ weights.T.astype(np.int64)+bias, labels)
        for domain, (pooled, _, labels) in features(params, head, dev).items()
    }
    scale = 2.**(31+shift)/multiplier

    def offset(delta):
        return np.rint(delta*scale).astype(np.int64)

    def measures(delta):
        row = measure(accumulators, multiplier, shift, offset(delta))
        return dict(source=name, steps=" ".join(map(str,delta.tolist())), selection=rank(row, targets), **row)

    current = np.zeros(len(bias), dtype=np.int16)
    record = measures(current)
    path = [record]
    for _ in range(25):
        best, new = record, current
        for axis in range(len(current)):
            for change in (-2,-1,1,2):
                if abs(current[axis]+change) > SHIFT_LIMIT:
                    continue
                candidate = current.copy()
                candidate[axis] += change
                row = measures(candidate)
                if row["selection"] > best["selection"] + 1e-10:
                    best, new = row, candidate
        if best is record:
            break
        record, current = best, new
        path.append(record)
    replacement = (bias.astype(np.int64)+offset(current)).astype(np.int32)
    return record, (weights, replacement, multiplier, shift), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_arguments(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(7)
    _, dev, _, _ = split_data(args)
    with threadpool_limits(limits=5, user_api="blas"):
        targets = evaluate(dev, read_bundle(VEHICLE))
        targets["bdd"] = evaluate(dev, read_bundle(ROAD))["bdd"]
        cases = {"existing_dashcam": ROAD, **{name: args.out/name for name in MODELS}}
        path, results = [], []
        for name, source in cases.items():
            picked, head, steps = choose(name, source, dev, targets)
            path.extend(steps)
            results.append((picked, head, source))
            print(name, steps[0]["cifar102"], steps[0]["bdd"], "to", picked["cifar102"], picked["bdd"],
                  "step", picked["steps"], "rank", round(picked["selection"], 6), flush=True)
    selected, head, origin = max(results, key=lambda item: item[0]["selection"])
    export(args.out/"calibrated", origin, head)
    table(args.out/"calibration_development.csv", path)
    table(args.out/"calibration_selected.csv", [selected])


if __name__ == "__main__":
    main()
