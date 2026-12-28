"""WiSE-FT interpolate full expanded-source models, never individual classifier rows."""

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

from select_cifar_shift import blend, recalibrate_norms
from select_truck_sources import measure
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import export_candidate
from train_truck_sources import BASE_SOURCES, NEW_SOURCES, load_base, load_vehicle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "coco_new-train", "coco_new-dev", "bdd-train", "bdd-dev", "visdrone-train", "visdrone-dev",
                 "uavdt-train", "uavdt-dev", "drone-train", "base", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--alphas", type=float, nargs="+", help="optional explicit full-model interpolation grid")
    parser.add_argument("--recalibrate", action="store_true", help="reset BN statistics instead of interpolating them")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    training, development, calibration = load_base(args)
    training, development, vehicle_calibration = load_vehicle(args, training, development, [])
    calibration = torch.cat(calibration[:2])
    del training, vehicle_calibration
    base_row = {source: measure(inputs, labels, read_bundle(args.base))
                for source, (inputs, labels) in development.items()}
    rows, ranked = [], []
    alphas = args.alphas if args.alphas is not None else np.linspace(.1, 1., 10)
    for amount in alphas:
        net = blend(args.base, args.candidate, float(amount))
        if args.recalibrate:
            recalibrate_norms(net, calibration)
        weights = quantize(net, calibration)
        metrics = {source: measure(inputs, labels, weights) for source, (inputs, labels) in development.items()}
        row = dict(alpha=float(amount), **{f"{source}_{key}": value
                for source, values in metrics.items() for key, value in values.items()})
        retained_ok = all(metrics[source]["all"] >= base_row[source]["all"] for source in BASE_SOURCES)
        retained_classes_ok = all(metrics[source][name] >= base_row[source][name]
                                  for source in BASE_SOURCES for name in ("car", "cat", "dog"))
        new_ok = all(metrics[source]["all"] >= base_row[source]["all"]
                     and metrics[source]["truck"] >= base_row[source]["truck"] for source in NEW_SOURCES)
        truck_gains = {source: metrics[source]["truck"] - base_row[source]["truck"] for source in NEW_SOURCES}
        passed = retained_ok and retained_classes_ok and new_ok and max(truck_gains.values()) > 0
        deltas = {source: (metrics[source]["all"] - base_row[source]["all"]) / metrics[source]["all_n"]
                  for source in development}
        row.update(passes=passed, retained_ok=retained_ok, retained_classes_ok=retained_classes_ok,
                   new_ok=new_ok, **{f"truck_gain_{source}": value for source, value in truck_gains.items()},
                   min_total_delta=min(deltas.values()), sum_total_delta=sum(deltas.values()))
        rows.append(row)
        key = (passed, min(deltas.values()), sum(deltas.values()), max(truck_gains.values()), sum(truck_gains.values()))
        ranked.append((key, row, net, weights))
        print(row, flush=True)
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, choice, net, weights = ranked[0]
    destination = args.out / ("selected" if choice["passes"] else "best_constrained")
    destination.mkdir(parents=True, exist_ok=True)
    x, labels = development["cifar"]
    export_candidate(destination, net, *weights, (x[:24].numpy(), labels[:24].numpy()))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "development.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "selection.json").write_text(json.dumps(dict(choice=choice, baseline=base_row,
        exported=destination.name, criterion="full-model WiSE-FT; retained sources/classes and new source totals/trucks non-decreasing"),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SELECTED", choice["alpha"], choice["passes"], flush=True)


if __name__ == "__main__":
    main()
