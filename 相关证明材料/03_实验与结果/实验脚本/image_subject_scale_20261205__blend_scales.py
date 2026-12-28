"""Compare weight interpolation within each training start using only development photos."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from shutil import copyfile

import torch

from train_scales import DOMAINS, data, evaluate, grouped, choose, table
from train_cifar_quadrants import export_candidate, split_indices
from train_cifar_transfer import stl_split
from train_cifar_multiview import quantize
from select_cifar_shift import MODEL_FILES, blend, recalibrate_norms

MODES = ("center", "scale")


def datasets(args):
    cifar, labels = data(args.cifar)
    val, train = split_indices(len(labels))
    stl, stl_labels = data(args.stl)
    stl_train, stl_val = stl_split(stl_labels.numpy())
    sources = ((cifar[train], labels[train]), data(args.shift_train),
               (stl[stl_train], stl_labels[stl_train]), data(args.context_train))
    rng = torch.Generator().manual_seed(20261257)
    calibration = torch.cat([source[choose(grouped(class_ids), count, rng)]
                             for (source, class_ids), count in zip(sources, (128,32,16,20), strict=True)])
    development = {
        "cifar": (cifar[val], labels[val]), "cifar102": data(args.shift_dev), "stl": (stl[stl_val], stl_labels[stl_val]),
        "context": data(args.context_dev), "coco": data(args.coco_dev),
    }
    return development, calibration


def load_existing(root, starts):
    rows = {}
    for start in starts:
        for mode in MODES:
            work = root / f"{start}_{mode}"
            with (work / "development.csv").open(newline="", encoding="utf-8") as source:
                for row in csv.DictReader(source):
                    checkpoint = row.pop("checkpoint")
                    alpha = 0.0 if checkpoint == "initial" else 1.0
                    rows[start, mode, checkpoint, alpha] = {key: int(value) for key, value in row.items()}
    return rows


def merge(initial, trained, alpha, calibration):
    model = blend(initial, trained, alpha)
    recalibrate_norms(model, calibration)
    return model, quantize(model, calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trials", "general", "vehicle", "cifar", "stl", "shift-train", "shift-dev",
                 "context-train", "context-dev", "coco-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    starts = {"scale_general": args.general, "scale_vehicle": args.vehicle}
    held, calibration = datasets(args)
    records = load_existing(args.trials, starts)
    anchor = {domain: max(row[domain] for key, row in records.items() if key[2] == "initial")
              for domain in DOMAINS}

    def rank(key):
        row = records[key]
        loss = [(row[domain] - anchor[domain]) / row[domain+"_n"] for domain in DOMAINS]
        return min(loss), mean(loss), row["cifar102_truck"]

    for start, mode, checkpoint, alpha in tuple(records):
        if alpha != 1.0:
            continue
        trained = args.trials / f"{start}_{mode}" / checkpoint
        for amount in (.25, .50, .75):
            _, model = merge(starts[start], trained, amount, calibration)
            result = evaluate(checkpoint, model, held)
            result.pop("checkpoint")
            records[start, mode, checkpoint, amount] = result
        print(start, mode, checkpoint, flush=True)
    selection = max((key for key in records if key[1] == "scale" and key[2] != "initial"), key=rank)
    matched = []
    start, _, checkpoint, amount = selection
    for mode in MODES:
        trained = args.trials / f"{start}_{mode}" / checkpoint
        folder = args.out / mode
        folder.mkdir(exist_ok=True)
        if amount == 1.0:
            for name in MODEL_FILES:
                copyfile(trained / name, folder / name)
        else:
            model, integer = merge(starts[start], trained, amount, calibration)
            x, y = held["cifar"]
            export_candidate(folder, model, *integer, (x[:24].numpy(), y[:24].numpy()))
        matched.append(dict(start=start, mode=mode, checkpoint=checkpoint, alpha=amount,
                            **records[start, mode, checkpoint, amount]))
    table(args.out / "selection.csv", matched)
    table(args.out / "development.csv",
          [dict(start=s, mode=m, checkpoint=e, alpha=a, **record) for (s, m, e, a), record in records.items()])
    print("Frozen matched device candidates:", start, checkpoint, amount, rank(selection), flush=True)


if __name__ == "__main__":
    main()
