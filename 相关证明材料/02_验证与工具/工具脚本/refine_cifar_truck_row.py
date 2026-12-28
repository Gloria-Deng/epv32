"""Refine a truck-only row blend against development and historical source guards."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images, table
from fit_cifar_pet_truck_rows import ACTIVE, measure
from train_cifar_cat_row import extract, load_parts
from train_cifar_int8 import requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export


DEV_SOURCES = ("cifar", "cifar102", "stl", "coco")
HIST_SOURCES = (("CIFAR-10", 0, 10000), ("CIFAR-10.1", 10000, 12000),
                ("CIFAR-10.2", 12000, 14000), ("STL-10", 14000, 21200),
                ("COCO", 21200, 21469), ("Open Images test", 21469, 21981),
                ("Open Images validation", 21981, 22365), ("CINIC-10", 22365, 23645))


def predictions_from_features(features, head):
    weights, bias, multiplier, shift = head
    sums = features.astype(np.int64) @ weights.astype(np.int64).T + bias
    return requant_int8(sums, multiplier, shift, 0).argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev",
                 "base", "candidate", "history", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, validation = load_parts(args)
    model = read_bundle(args.base)
    params, base = model
    _, candidate = read_bundle(args.candidate)
    with threadpool_limits(limits=4, user_api="blas"):
        development = [(features.astype(np.int64), scores, truth)
                       for features, scores, truth in extract(model, validation)]
        good = [truth == scores.argmax(1) for _, scores, truth in development]
        base_row = measure(development, base, good)
        raw, labels = raw_images(args.history)
        from train_cifar_transfer import pixels
        from train_cifar_int8 import forward_int8
        from tools.cifar_quadrants import quadrant_features
        history = pixels(raw, 12)
        feature_parts = []
        for start in range(0, len(history), 256):
            _, layers = forward_int8(history[start:start+256].numpy(), params, want_layers=True)
            feature_parts.append(quadrant_features(layers["l2"], include_mean=True))
        history_features = np.concatenate(feature_parts)
        base_pred = predictions_from_features(history_features, base)
        base_theta = decode(base, (9,))
        candidate_theta = decode(candidate, (9,))
        rows = []
        for step in range(args.steps + 1):
            amount = step / args.steps
            head = encode(base_theta + amount * (candidate_theta - base_theta), base, (9,))
            row = measure(development, head, good)
            total_ok = all(row[f"{source}_all"] >= base_row[f"{source}_all"] for source in DEV_SOURCES)
            car_ok = all(row[f"{source}_automobile"] >= base_row[f"{source}_automobile"] for source in DEV_SOURCES)
            target_ok = all(row[f"{source}_{cat}"] >= base_row[f"{source}_{cat}"]
                            for source in DEV_SOURCES for cat in ("cat", "dog"))
            target_ok &= row["coco_truck"] >= base_row["coco_truck"]
            truck_gain = row["cifar102_truck"] - base_row["cifar102_truck"]
            dev_pass = total_ok and car_ok and target_ok and truck_gain > 0
            pred = predictions_from_features(history_features, head)
            deltas = {}
            for name, start, end in HIST_SOURCES:
                deltas[name] = int((pred[start:end] == labels[start:end]).sum()
                                   - (base_pred[start:end] == labels[start:end]).sum())
            history_pass = min(deltas.values()) >= 0
            passed = dev_pass and history_pass
            rank = (passed, history_pass, min(deltas.values()), sum(deltas.values()),
                    dev_pass, truck_gain, -amount)
            rows.append((dict(amount=amount, passes=passed, dev_pass=dev_pass,
                              history_pass=history_pass, truck_gain=truck_gain,
                              min_history_delta=min(deltas.values()),
                              sum_history_delta=sum(deltas.values()), rank=rank,
                              **{f"history_{k}": v for k, v in deltas.items()}, **row), head))
            print(amount, passed, deltas, flush=True)
    rows.sort(key=lambda item: item[0]["rank"], reverse=True)
    chosen, head = rows[0]
    export(args.out / ("selected" if chosen["passes"] else "best_constrained"), args.base, head)
    fields = list(dict.fromkeys(key for row, _ in rows for key in row))
    with (args.out / "development.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row, _ in rows)
    (args.out / "selection.json").write_text(json.dumps(dict(choice=chosen, base=base_row),
                                                          ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", chosen["amount"], chosen["passes"], chosen["rank"], flush=True)


if __name__ == "__main__":
    main()
