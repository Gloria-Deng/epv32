"""Freeze a matched input-size comparison and fit its higher-budget mirror threshold."""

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
import torch

from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import margins
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores, split_indices
from train_cifar_transfer import pixels, stl_split


DOMAINS = ("cifar", "stl", "coco")


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def rate(delta, sizes):
    gains = [change/size for change, size in zip(delta, sizes, strict=True)]
    return (min(gains), sum(gains))


def choose(directories, sizes, out):
    trials = {path.name: (path, read(path / "candidates.csv")) for path in directories}
    paired = []
    for key, (directory, rows) in trials.items():
        if not key.endswith("12"):
            continue
        old, reference = trials[key[:-2]+"10"]
        for low, high in zip(reference, rows, strict=True):
            delta = [int(high[domain])-int(low[domain]) for domain in DOMAINS]
            paired.append((rate(delta, sizes), old / low["candidate"], directory / high["candidate"],
                           dict(start=key[:-2], epoch=high["candidate"],
                                **{f"{domain}_{size}": row[domain] for domain in DOMAINS
                                   for size, row in ((10, low), (12, high))})))
    selected = max(paired, key=lambda row: row[0])
    pairs = []
    for key in sorted({pair[-1]["start"] for pair in paired}):
        pair = next(item for item in paired if item[-1]["start"] == key and item[-1]["epoch"] == selected[-1]["epoch"])
        for size, path in zip((10, 12), pair[1:3], strict=True):
            name = f"{key}{size}"
            target = out / name
            target.mkdir(exist_ok=True)
            for member in ("cifar_int8.h", "cifar_quadrants.npz", "model.pt"):
                copyfile(path / member, target / member)
            pairs.append(dict(trial=name, epoch=pair[-1]["epoch"], selected=pair == selected and size == 12))
    table(out / "frozen.csv", pairs)
    table(out / "paired_development.csv", [pair[-1] for pair in paired])
    table(out / "development_by_class.csv", [dict(trial=name, **row) for name, (_, rows) in trials.items() for row in rows])
    return out / f'{selected[-1]["start"]}12'


def calibrate(model, sources, budget, single, mirror, out):
    reference = read_bundle(model)
    cache = [(labels, int8_scores(x, *reference).astype(np.int16),
              int8_scores(x.flip(-1), *reference).astype(np.int16)) for x, labels in sources]
    results = []
    for threshold in range(-1, 11):
        tests = []
        for labels, first, second in cache:
            repeat = margins(first) <= threshold
            final = first + second * repeat[:, None]
            tests.append((int((final.argmax(1) == labels).sum()), int(repeat.sum()), len(labels)))
        result = dict(threshold=threshold)
        for name, (correct, repetitions, images) in zip(DOMAINS, tests, strict=True):
            result.update({f"{name}_correct": correct, f"{name}_repeats": repetitions,
                           f"{name}_cycles": round(single + mirror * repetitions / images, 2)})
        results.append(result)
    table(out / "mirror_development.csv", results)
    base = results[0]
    allowed = [row for row in results if all(row[f"{name}_cycles"] <= budget for name in DOMAINS)]
    def rank(row):
        gains = [row[f"{key}_correct"] - base[f"{key}_correct"] for key in DOMAINS]
        return (*rate(gains, [len(y) for _, y in sources]), -row["threshold"])
    choice = max(allowed, key=rank)
    table(out / "mirror_choice.csv", [dict(model=model.name, budget=budget, **choice)])
    print("Selected", model.name, "mirror", choice, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "stl", "coco-dev", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("budget", "single-cycles", "mirror-cycles"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--trials", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    raw, labels = raw_images(args.train)
    cifar, _ = split_indices(len(labels))
    stl, stl_labels = raw_images(args.stl)
    _, stl_dev = stl_split(stl_labels)
    coco, coco_labels = raw_images(args.coco_dev)
    sources = ((pixels(raw[cifar], 12), labels[cifar]), (pixels(stl[stl_dev], 12), stl_labels[stl_dev]),
               (pixels(coco, 12), coco_labels))
    model = choose(args.trials, [len(y) for _, y in sources], args.out)
    calibrate(model, sources, args.budget, args.single_cycles, args.mirror_cycles, args.out)


if __name__ == "__main__":
    main()
