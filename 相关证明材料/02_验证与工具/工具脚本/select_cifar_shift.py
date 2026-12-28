"""Combine a starting model and its fine-tuned weights into one quantized classifier."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from diagnose_cifar_transfer import raw_images, table
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, split_indices
from train_cifar_robust_replay import measure_single
from train_cifar_transfer import pixels, stl_split


SOURCES = ("cifar", "stl", "coco", "cifar102")
AMOUNTS = (.25, .5, .75, 1.)
MODEL_FILES = ("model.pt", "cifar_int8.h", "cifar_quadrants.npz")


def datasets(args):
    cifar, labels = raw_images(args.cifar)
    val, train = split_indices(len(labels))
    original = pixels(cifar[val], 12), labels[val]
    calibration = pixels(cifar[train[:1536]], 12)
    del cifar
    stl, stl_labels = raw_images(args.stl)
    _, stl_dev = stl_split(stl_labels)
    coco, coco_labels = raw_images(args.coco_dev)
    shift, shift_labels = raw_images(args.shift_dev)
    extra, _ = raw_images(args.shift_train)
    rng = np.random.default_rng(20261295)
    extra_calibration = pixels(extra[rng.permutation(len(extra))[:512]], 12)
    development = (original, (pixels(stl[stl_dev], 12), stl_labels[stl_dev]),
                   (pixels(coco, 12), coco_labels), (pixels(shift, 12), shift_labels))
    return development, torch.cat((calibration, extra_calibration))


@torch.no_grad()
def recalibrate_norms(net, calibration):
    norms = [layer for layer in net.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
    momentums = [layer.momentum for layer in norms]
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None
    net.train()
    order = torch.randperm(len(calibration), generator=torch.Generator().manual_seed(20261296))
    for ids in order.split(256):
        net(calibration[ids].contiguous(memory_format=torch.channels_last))
    for layer, momentum in zip(norms, momentums, strict=True):
        layer.momentum = momentum
    net.eval()


def blend(initial, fine_tuned, amount):
    before = torch.load(initial / "model.pt", map_location="cpu", weights_only=True)
    after = torch.load(fine_tuned / "model.pt", map_location="cpu", weights_only=True)
    model = QuadrantNet(initial / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    combined = {key: value.lerp(after[key], amount) if value.is_floating_point() else after[key]
                for key, value in before.items()}
    model.load_state_dict(combined)
    return model


def measure_blend(start, initial, tuned, amount, calibration, validation):
    net = blend(initial, tuned, amount)
    recalibrate_norms(net, calibration)
    weights = quantize(net, calibration)
    row = measure_single(weights, validation, tuned.name, 12)
    return net, weights, dict(start=start, alpha=amount, **row)


def rank(row, strongest, validation):
    gains = [(row[name]-strongest[name])/len(y) for name, (_, y) in zip(SOURCES, validation, strict=True)]
    return min(gains), sum(gains), row["cifar102_9"], -row["alpha"]


def export(out, net, weights, validation):
    out.mkdir(exist_ok=True)
    x, labels = validation[0]
    export_candidate(out, net, *weights, (x[:24].numpy(), labels[:24]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-dev", "shift-dev", "shift-train", "trials", "starts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    args.out.mkdir(parents=True, exist_ok=True)
    validation, calibration = datasets(args)
    starts = {name: args.starts / f"{name}12" for name in ("formal", "mixed")}
    original = [dict(start=name, recipe="original", alpha=0.,
                     **measure_single(read_bundle(path), validation, "original", 12))
                for name, path in starts.items()]
    strongest = {name: max(row[name] for row in original) for name in SOURCES}
    rows = list(original)
    best = None
    best_truck = None
    for start, path in starts.items():
        for epoch in ("epoch3", "epoch6"):
            tuned = args.trials / f"{start}_adapt" / epoch
            for amount in AMOUNTS:
                model, weights, result = measure_blend(start, path, tuned, amount, calibration, validation)
                row = dict(recipe="adapted", **result)
                rows.append(row)
                key = rank(row, strongest, validation)
                if best is None or key > best[0]:
                    best = key, row
                    export(args.out / "selected", model, weights, validation)
                truck_key = (row["cifar102_9"], row["cifar102"], *key)
                if best_truck is None or truck_key > best_truck[0]:
                    best_truck = truck_key, row
                    export(args.out / "vehicle_selected", model, weights, validation)
                print(row, flush=True)

    _, choice = best
    start, epoch, alpha = (choice[key] for key in ("start", "candidate", "alpha"))
    for directory, recipe, amount in (("matched_control", "control", alpha), ("unblended", "adapt", 1.)):
        tuned = args.trials / f"{start}_{recipe}" / epoch
        model, weights, result = measure_blend(start, starts[start], tuned, amount, calibration, validation)
        metadata = dict(recipe=directory, **result)
        rows.append(metadata)
        export(args.out / directory, model, weights, validation)
    parent = args.out / "parent"
    parent.mkdir(exist_ok=True)
    for name in MODEL_FILES:
        copyfile(starts[start]/name, parent/name)
    _, vehicle = best_truck
    truck_start, truck_epoch, truck_alpha = (vehicle[key] for key in ("start", "candidate", "alpha"))
    for directory, recipe, amount in (("vehicle_control", "control", truck_alpha),
                                      ("vehicle_unblended", "adapt", 1.)):
        tuned = args.trials / f"{truck_start}_{recipe}" / truck_epoch
        model, weights, result = measure_blend(truck_start, starts[truck_start], tuned, amount, calibration, validation)
        rows.append(dict(recipe=directory, **result))
        export(args.out / directory, model, weights, validation)
    table(args.out / "development.csv", rows)
    table(args.out / "selection.csv", [dict(role="all_sources", **choice), dict(role="truck", **vehicle)])
    print("Selected", choice, "truck", vehicle, flush=True)


if __name__ == "__main__":
    main()
