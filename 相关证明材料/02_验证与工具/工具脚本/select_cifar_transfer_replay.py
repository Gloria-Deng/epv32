"""Choose a mixed-source mirror model without changing the first pass or replay count."""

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
from shutil import copyfile

import numpy as np
import torch

from cifar_pixels import area_pixels
from diagnose_cifar_transfer import raw_images
from eval_cifar_flip import margins
from eval_cifar_image_transfer import DENOMINATOR, training_scale
from train_cifar_multiview import RELEASE, RELEASE_MARGIN, read_bundle
from train_cifar_quadrants import int8_scores, split_indices
from train_cifar_transfer import pixels, stl_split


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(views, model, numerator):
    result = []
    for x, labels, first, selected in views:
        final = first.copy()
        if selected.any():
            index = x[selected].flip(-1)
            second = int8_scores(index, *model).astype(np.int32)
            final[selected] += (second * numerator + DENOMINATOR // 2) >> 16
        result.append(int(np.count_nonzero(final.argmax(1) == labels)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cifar", "stl", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    args.out.mkdir(parents=True, exist_ok=True)
    cifar, cy = raw_images(args.cifar)
    stl, sy = raw_images(args.stl)
    val, train = split_indices(len(cy))
    _, stl_val = stl_split(sy)
    cal_raw = cifar[train[:2048]]
    cal_standard = torch.from_numpy(area_pixels(cal_raw, 10) / 127.5 - 1)
    cal_quantized = pixels(cal_raw)
    release = read_bundle(RELEASE)
    primary = training_scale(RELEASE, cal_standard)
    cache = []
    for inputs, labels in ((pixels(cifar[val]), cy[val]), (pixels(stl[stl_val]), sy[stl_val])):
        first = int8_scores(inputs, *release).astype(np.int32)
        cache.append((inputs, labels, first, margins(first) <= RELEASE_MARGIN))
    base = compare(cache, release, DENOMINATOR)
    sizes = [len(row[1]) for row in cache]
    print("Formal development:", base, "replays", [int(row[3].sum()) for row in cache], flush=True)
    rows, best = [], None
    for bundle in args.candidates:
        candidate = read_bundle(bundle)
        scale = training_scale(bundle, cal_quantized)
        enhanced = [int8_scores(x[selected].flip(-1), *candidate).astype(np.int32)
                    for x, _, _, selected in cache]
        for gain in (.25, .375, .5, .625, .75, .875, 1.0, 1.125, 1.25):
            numerator = round(scale / primary * gain * DENOMINATOR)
            correct = []
            for (_, labels, first, selected), scores in zip(cache, enhanced, strict=True):
                final = first.copy()
                final[selected] += (scores * numerator + DENOMINATOR // 2) >> 16
                correct.append(int(np.count_nonzero(final.argmax(1) == labels)))
            delta = [(new-old)/size for new, old, size in zip(correct, base, sizes, strict=True)]
            setting = (min(delta), sum(delta), delta[0], -abs(1-gain))
            tag = f"{bundle.parent.name}/{bundle.name}"
            row = dict(candidate=tag, gain=gain, numerator=numerator,
                       cifar_correct=correct[0], stl_correct=correct[1], rank=setting)
            rows.append(row)
            if bundle.name == "mixed-source" and (best is None or setting > best[0]):
                best = setting, bundle, primary, scale, row
    save_table(args.out/"replay_validation.csv", rows)
    _, bundle, primary, scale, choice = best
    destination = args.out/"replay_model"
    destination.mkdir(exist_ok=True)
    for name in ("model.pt", "cifar_int8.h", "cifar_quadrants.npz", "selection.json"):
        copyfile(bundle/name, destination/name)
    save_table(destination/"fusion_scale.csv",
               [dict(release_scale=primary, candidate_scale=scale, gain=choice["gain"],
                     numerator=choice["numerator"], denominator=DENOMINATOR)])
    (args.out/"replay_choice.json").write_text(json.dumps(choice, indent=2)+"\n", encoding="utf-8")
    print("Frozen replay:", choice, flush=True)


if __name__ == "__main__":
    main()
