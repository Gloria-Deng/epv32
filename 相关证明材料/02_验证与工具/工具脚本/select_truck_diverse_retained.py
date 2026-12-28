"""Select diverse-source candidates under retained-source and truck gates."""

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

import torch

from train_cifar_multiview import read_bundle
from train_truck_diverse_retained import DIVERSE, RETAINED, load_base, load_diverse, load_vehicle
from select_truck_sources import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "coco_new-train", "coco_new-dev", "bdd-train", "bdd-dev", "visdrone-train", "visdrone-dev",
                 "uavdt-train", "uavdt-dev", "drone-train", "mio-train", "mio-dev",
                 "traffic-train", "traffic-dev",
                 "base", "trials", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    training, development, calibration = load_base(args)
    training, development, vehicle_calibration = load_vehicle(args, training, development, [])
    training, development = load_diverse(args, training, development)
    del training, calibration, vehicle_calibration
    base_model = read_bundle(args.base)
    base_row = {source: measure(inputs, labels, base_model) for source, (inputs, labels) in development.items()}
    retained_eval = tuple(source for source in RETAINED if source in development)
    rows = [dict(candidate="original", **{f"{source}_{key}": value
            for source, metrics in base_row.items() for key, value in metrics.items()})]
    ranked = []
    for bundle in sorted(args.trials.glob("epoch*")):
        if not bundle.is_dir():
            continue
        model = read_bundle(bundle)
        metrics = {source: measure(inputs, labels, model) for source, (inputs, labels) in development.items()}
        row = dict(candidate=bundle.name, **{f"{source}_{key}": value
                for source, values in metrics.items() for key, value in values.items()})
        retained_ok = all(metrics[source]["all"] >= base_row[source]["all"] for source in retained_eval)
        retained_classes_ok = all(metrics[source][name] >= base_row[source][name]
                                  for source in retained_eval for name in ("car", "cat", "dog"))
        diverse_ok = all(metrics[source]["all"] >= base_row[source]["all"]
                         and metrics[source]["truck"] >= base_row[source]["truck"] for source in DIVERSE)
        truck_gains = {source: metrics[source]["truck"] - base_row[source]["truck"] for source in DIVERSE}
        passed = retained_ok and retained_classes_ok and diverse_ok and max(truck_gains.values()) > 0
        deltas = {source: (metrics[source]["all"] - base_row[source]["all"]) / metrics[source]["all_n"]
                  for source in development}
        row.update(passes=passed, retained_ok=retained_ok, retained_classes_ok=retained_classes_ok,
                   diverse_ok=diverse_ok, **{f"truck_gain_{source}": value for source, value in truck_gains.items()},
                   min_total_delta=min(deltas.values()), sum_total_delta=sum(deltas.values()))
        rows.append(row)
        key = (passed, min(deltas.values()), sum(deltas.values()), max(truck_gains.values()), sum(truck_gains.values()))
        ranked.append((key, bundle.name, row))
        print(row, flush=True)
    if not ranked:
        raise RuntimeError("No diverse-source candidates found")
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
    (args.out / "selection.json").write_text(json.dumps(dict(choice=choice, baseline=base_row,
        exported=destination.name, criterion="retained sources/classes and diverse source totals/trucks non-decreasing; at least one diverse-source truck gain"),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SELECTED", epoch, choice["passes"], flush=True)


if __name__ == "__main__":
    main()
