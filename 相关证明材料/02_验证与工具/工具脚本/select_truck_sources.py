"""Select direct full-network candidates trained on expanded truck sources."""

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
from shutil import copytree

import numpy as np
import torch

from diagnose_cifar_transfer import table
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_truck_sources import BASE_SOURCES, NEW_SOURCES, SOURCES, load_base, load_vehicle


def measure(inputs, labels, model):
    predicted = int8_scores(inputs, *model).argmax(1)
    truth = labels.numpy()
    correct = predicted == truth
    result = {"all": int(correct.sum()), "all_n": len(truth)}
    for label, name in ((1, "car"), (3, "cat"), (5, "dog"), (9, "truck")):
        take = truth == label
        result[name] = int(correct[take].sum())
        result[name + "_n"] = int(take.sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "coco_new-train", "coco_new-dev", "bdd-train", "bdd-dev", "visdrone-train", "visdrone-dev",
                 "uavdt-train", "uavdt-dev", "drone-train", "base", "trials", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    training, development, calibration = load_base(args)
    training, development, calibration = load_vehicle(args, training, development, calibration)
    del training, calibration
    base_row = {source: measure(inputs, labels, read_bundle(args.base))
                for source, (inputs, labels) in development.items()}
    rows = [dict(candidate="original", **{f"{source}_{key}": value
            for source, metrics in base_row.items() for key, value in metrics.items()})]
    ranked = []
    for bundle in sorted(args.trials.glob("epoch*")):
        if not bundle.is_dir():
            continue
        epoch = bundle.name
        model = read_bundle(bundle)
        metrics = {source: measure(inputs, labels, model) for source, (inputs, labels) in development.items()}
        row = dict(candidate=epoch, **{f"{source}_{key}": value
                for source, values in metrics.items() for key, value in values.items()})
        retained_ok = all(metrics[source]["all"] >= base_row[source]["all"] for source in BASE_SOURCES)
        retained_classes_ok = all(metrics[source][name] >= base_row[source][name]
                                  for source in BASE_SOURCES for name in ("car", "cat", "dog"))
        new_ok = all(metrics[source]["all"] >= base_row[source]["all"]
                     and metrics[source]["truck"] >= base_row[source]["truck"] for source in NEW_SOURCES)
        truck_gains = {source: metrics[source]["truck"] - base_row[source]["truck"] for source in NEW_SOURCES}
        passed = retained_ok and retained_classes_ok and new_ok and max(truck_gains.values()) > 0
        total_deltas = {source: (metrics[source]["all"] - base_row[source]["all"]) / metrics[source]["all_n"]
                        for source in development}
        row.update(passes=passed, retained_ok=retained_ok, retained_classes_ok=retained_classes_ok,
                   new_ok=new_ok, **{f"truck_gain_{source}": value for source, value in truck_gains.items()},
                   min_total_delta=min(total_deltas.values()), sum_total_delta=sum(total_deltas.values()))
        rows.append(row)
        key = (passed, min(total_deltas.values()), sum(total_deltas.values()), max(truck_gains.values()),
               sum(truck_gains.values()))
        ranked.append((key, epoch, row))
        print(row, flush=True)
    if not ranked:
        raise RuntimeError("No expanded-source candidates found")
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, epoch, choice = ranked[0]
    destination = args.out / ("selected" if choice["passes"] else "best_constrained")
    if destination.exists():
        raise FileExistsError(destination)
    copytree(args.trials / epoch, destination)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "development.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    selection = dict(choice=choice, baseline=base_row, exported=destination.name,
                     criterion="retained sources/classes and new source totals/trucks non-decreasing; at least one new-source truck gain")
    (args.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", epoch, choice["passes"], flush=True)


if __name__ == "__main__":
    main()
