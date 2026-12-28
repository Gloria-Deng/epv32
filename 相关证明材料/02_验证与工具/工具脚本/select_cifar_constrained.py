"""Select constrained 12×12 candidates that do not trade away source accuracy."""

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

from diagnose_cifar_transfer import raw_images, table
from select_cifar_shift import blend, recalibrate_norms
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import export_candidate, split_indices
from train_cifar_robust_replay import measure_single
from train_cifar_transfer import pixels, stl_split


SOURCES = ("cifar", "stl", "coco", "cifar102")
AMOUNTS = (.25, .5, .75, 1.)


def datasets(args):
    cifar, labels = raw_images(args.cifar)
    valid, training = split_indices(len(labels))
    cifar_dev = pixels(cifar[valid], 12)
    calibration_cifar = pixels(cifar[training[:1536]], 12)
    del cifar
    stl, stl_labels = raw_images(args.stl)
    _, stl_dev = stl_split(stl_labels)
    coco, coco_labels = raw_images(args.coco_dev)
    shift, shift_labels = raw_images(args.cifar102_dev)
    shift_train, _ = raw_images(args.cifar102_train)
    rng = np.random.default_rng(20261301)
    calibration_shift = pixels(shift_train[rng.permutation(len(shift_train))[:512]], 12)
    with np.load(args.coco_train) as stored:
        coco_calibration = pixels(stored["images"][:256].transpose(0, 3, 1, 2), 12)
    validation = (
        (cifar_dev, labels[valid]),
        (pixels(stl[stl_dev], 12), stl_labels[stl_dev]),
        (pixels(coco, 12), coco_labels),
        (pixels(shift, 12), shift_labels),
    )
    calibration = torch.cat((calibration_cifar, calibration_shift, coco_calibration))
    return validation, calibration


def export(out, net, weights, validation):
    out.mkdir(parents=True, exist_ok=True)
    x, labels = validation[0]
    export_candidate(out, net, *weights, (x[:24].numpy(), labels[:24]))


def source_gains(row, baseline):
    return {name: row[name] - baseline[name] for name in SOURCES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "trials", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    validation, calibration = datasets(args)

    baselines = []
    for path in args.baseline:
        row = dict(start=path.name, alpha=0.,
                   **measure_single(read_bundle(path), validation, "original", 12))
        baselines.append(row)
    table(args.out / "baselines.csv", baselines)
    best_baseline = {name: max(row[name] for row in baselines) for name in SOURCES}
    for label in (1, 3, 5, 9):
        for source in SOURCES:
            key = f"{source}_{label}"
            best_baseline[key] = max(row[key] for row in baselines)

    rows = list(baselines)
    ranked = []
    for start in args.start:
        for epoch in ("epoch3", "epoch6"):
            tuned = args.trials / f"{start.name}_constrained" / epoch
            if not tuned.is_dir():
                continue
            for amount in AMOUNTS:
                net = blend(start, tuned, amount)
                recalibrate_norms(net, calibration)
                weights = quantize(net, calibration)
                measured = measure_single(weights, validation, f"{start.name}_{epoch}", 12)
                row = dict(start=start.name, alpha=amount, **measured)
                gains = source_gains(row, best_baseline)
                truck_gain = row["cifar102_9"] - best_baseline["cifar102_9"]
                cat_gain = row["coco_3"] - best_baseline["coco_3"]
                dog_gain = row["coco_5"] - best_baseline["coco_5"]
                passed = (min(gains.values()) >= 0 and truck_gain > 0
                          and cat_gain >= 0 and dog_gain >= 0)
                row.update({f"gain_{name}": value for name, value in gains.items()})
                row.update(passes=passed, truck_gain=truck_gain, cat_gain=cat_gain, dog_gain=dog_gain)
                rows.append(row)
                key = (passed, min(gains.values()), sum(gains.values()), truck_gain,
                       cat_gain + dog_gain, -amount)
                ranked.append((key, row, net, weights))
                print(row, flush=True)
    if not ranked:
        raise RuntimeError("No constrained candidates were found")
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, choice, net, weights = ranked[0]
    destination = args.out / ("selected" if choice["passes"] else "best_constrained")
    export(destination, net, weights, validation)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "development.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    selection = dict(choice=choice, best_baseline=best_baseline,
                     criterion="all four development sources non-decreasing; CIFAR-10.2 truck strictly higher; COCO cat/dog non-decreasing",
                     exported=destination.name)
    (args.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", selection, flush=True)


if __name__ == "__main__":
    main()
