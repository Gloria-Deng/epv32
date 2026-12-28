"""Freeze one replay candidate and its same-start comparison using development images."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np

from diagnose_cifar_transfer import table
from eval_cifar_image_transfer import DENOMINATOR
from train_cifar_robust_replay import NAMES


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def setting(row, best_previous, sizes):
    gain = [(int(row[name]) - best_previous[name])/size for name, size in zip(NAMES, sizes, strict=True)]
    focus = sum(int(row[f"coco_{label}"]) for label in (1, 3, 5, 9))

    return min(gain), sum(gain), focus, gain[0]


def freeze(directory, row, role, out):
    source = directory / row["candidate"]
    target = out / role
    target.mkdir(exist_ok=True)
    for name in ("model.pt", "cifar_int8.h", "cifar_quadrants.npz"):
        copyfile(source/name, target/name)
    table(target / "fusion_scale.csv",
          [dict(release_scale=row["release_scale"], candidate_scale=row["candidate_scale"],
                gain=row["gain"], numerator=row["numerator"], denominator=DENOMINATOR)])
    return dict(role=role, training=directory.name, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    with np.load(args.coco_dev) as file:
        sizes = (4000, 900, len(file["labels"]))
    controls = read(args.trials[0] / "controls.csv")
    old = {name: max(int(row[name]) for row in controls) for name in NAMES}
    trials = {}
    for directory in args.trials:
        if read(directory / "controls.csv") != controls:
            raise ValueError("Development sets disagree across the training trials")
        trials[directory] = read(directory / "candidates.csv")
    all_rows = [(directory, row) for directory, rows in trials.items() for row in rows]
    winner, chosen = max(all_rows, key=lambda item: setting(item[1], old, sizes))
    start, mode = winner.name.rsplit("_", 1)
    opposite = "plain" if mode == "swaps" else "swaps"
    paired = winner.with_name(f"{start}_{opposite}")
    match = next(row for row in trials[paired]
                 if (row["candidate"], row["gain"]) == (chosen["candidate"], chosen["gain"]))
    args.out.mkdir(parents=True, exist_ok=True)
    data = [freeze(winner, chosen, "selected", args.out), freeze(paired, match, "matched", args.out)]
    table(args.out / "frozen.csv", data)
    table(args.out / "controls.csv", controls)
    table(args.out / "validation.csv", [dict(training=directory.name, **row) for directory, row in all_rows])
    print(data, flush=True)


if __name__ == "__main__":
    main()
