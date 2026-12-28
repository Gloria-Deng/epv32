"""Select one matched training comparison using development images only."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from train_contexts import (LABELS, STUDY, context_pool, evaluate, quantize, select_context, source,
                            split_indices, stl_split)
from diagnose_cifar_transfer import table
from select_cifar_shift import MODEL_FILES, blend, export, recalibrate_norms
from train_cifar_multiview import read_bundle

STARTS = ("formal12", "mixed12")
MODES = ("ordinary", "style")
DOMAINS = ("cifar", "stl", "cifar102", "context")
AMOUNTS = (.25, .5, .75, 1.)


def mean_categories(row):
    return np.mean([row[f"context_{name}"] / row[f"context_{name}_n"] for name in LABELS])


def tradeoff(pair, initial):
    rates = [np.mean([(row[name] - initial[name]) / initial[name+"_n"] for row in pair])
             for name in DOMAINS[:-1]]
    fresh = float(np.mean([mean_categories(row) for row in pair])) - mean_categories(initial)
    return min(*rates, fresh), np.mean(rates + [fresh]), fresh


def copy_model(source, target):
    target.mkdir(exist_ok=True)
    for name in MODEL_FILES:
        copyfile(source / name, target / name)


def focus(args):
    records = {}
    for start in STARTS:
        for mode in MODES:
            path = args.trials / f"{start}_{mode}" / "development.csv"
            with path.open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    key = start, mode, row["candidate"]
                    records[key] = {k: int(value) for k, value in row.items() if k != "candidate"}
    trials = [(start, epoch) for start, mode, epoch in records if mode == MODES[0] and epoch != "initial"]

    def rank(trial):
        start, epoch = trial
        before = records[start, MODES[0], "initial"]
        pair = [records[start, mode, epoch] for mode in MODES]
        gains = [(row["context_"+label] - before["context_"+label]) / before["context_"+label+"_n"]
                 for row in pair for label in LABELS]
        return min(gains), np.mean(gains), tradeoff(pair, before)

    start, epoch = max(trials, key=rank)
    initial = args.starts / start
    selected = [dict(start=start, epoch="initial", mode="initial",
                     **records[start, MODES[0], "initial"])]
    copy_model(initial, args.out / "initial")
    for mode in MODES:
        copy_model(args.trials / f"{start}_{mode}" / epoch, args.out / mode)
        selected.append(dict(start=start, epoch=epoch, mode=mode, **records[start, mode, epoch]))
    table(args.out / "selected.csv", selected)
    print("Frozen context-focused checkpoints", start, epoch, "selection", rank((start, epoch)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trials", "starts", "cifar", "stl", "cifar102-dev", "context-train", "context-dev", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--focus-only", action="store_true", help="choose a matched pair without interpolation")
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.focus_only:
        focus(args)
        return
    cifar, labels = source(args.cifar)
    val, train = split_indices(len(cifar))
    stl, stl_labels = source(args.stl)
    _, stl_dev = stl_split(stl_labels)
    context, _, pools = context_pool(args.context_train)
    cal_ids = select_context(pools, torch.Generator().manual_seed(20261205))
    calibration = torch.cat((cifar[train[:1536]], context[cal_ids]))
    validation = {"cifar": (cifar[val], labels[val]), "stl": (stl[stl_dev], stl_labels[stl_dev]),
                  "cifar102": source(args.cifar102_dev), "context": source(args.context_dev)}
    inputs_and_labels = [validation["cifar"]]
    records = []
    trials = []
    for start in STARTS:
        initial = args.starts / start
        control = evaluate("initial", read_bundle(initial), validation)
        for mode in MODES:
            with (args.trials / f"{start}_{mode}" / "development.csv").open(encoding="utf-8") as stream:
                checkpoints = [row["candidate"] for row in csv.DictReader(stream) if row["candidate"] != "initial"]
            for epoch in checkpoints:
                trials.append((start, mode, epoch))
        records.append(dict(start=start, epoch="initial", mode="initial", alpha=0., **control))
    initial_rows = {row["start"]: row for row in records}
    fitted = {}
    for start, mode, epoch in trials:
        initial = args.starts / start
        checkpoint = args.trials / f"{start}_{mode}" / epoch
        for amount in AMOUNTS:
            net = blend(initial, checkpoint, amount)
            recalibrate_norms(net, calibration)
            weights = quantize(net, calibration)
            measured = evaluate(epoch, weights, validation)
            row = dict(start=start, epoch=epoch, mode=mode, alpha=amount, **measured)
            records.append(row)
            fitted[start, epoch, amount, mode] = row
        print(start, mode, epoch, flush=True)
    selections = [(start, epoch, amount) for start, epoch, amount, mode in fitted if mode == MODES[0]]
    def rank(choice):
        pair = [fitted[*choice, mode] for mode in MODES]
        return tradeoff(pair, initial_rows[choice[0]])
    start, epoch, amount = max(selections, key=rank)
    initial = args.starts / start
    selected = [initial_rows[start]]
    for mode in MODES:
        checkpoint = args.trials / f"{start}_{mode}" / epoch
        net = blend(initial, checkpoint, amount)
        recalibrate_norms(net, calibration)
        export(args.out / mode, net, quantize(net, calibration), inputs_and_labels)
        selected.append(fitted[start, epoch, amount, mode])
    copy_model(initial, args.out / "initial")
    table(args.out / "development.csv", records)
    table(args.out / "selected.csv", selected)
    print("Frozen", start, epoch, amount, "selection", rank((start, epoch, amount)), flush=True)


if __name__ == "__main__":
    main()
