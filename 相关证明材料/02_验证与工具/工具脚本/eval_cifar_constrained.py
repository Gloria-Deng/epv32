"""Evaluate constrained candidates and baselines on fixed image arrays."""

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

import numpy as np
import torch

from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import CLASSES
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_cifar_transfer import pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    models = {"candidate": read_bundle(args.candidate)}
    models.update({path.name: read_bundle(path) for path in args.baseline})
    summary, per_image = [], []
    for path in args.dataset:
        raw, labels = raw_images(path)
        inputs = pixels(raw, 12)
        predictions, scores = {}, {}
        for name, model in models.items():
            score = int8_scores(inputs, *model)
            scores[name] = score
            predictions[name] = score.argmax(1)
        candidate = predictions["candidate"]
        for name, prediction in predictions.items():
            for label, category in enumerate(CLASSES):
                take = labels == label
                if not take.any():
                    continue
                old = candidate[take] == label
                new = prediction[take] == label
                summary.append(dict(dataset=path.stem, model=name, label=category,
                                    images=int(take.sum()), correct=int((prediction[take] == label).sum()),
                                    candidate_correct=int(old.sum()), model_correct=int(new.sum()),
                                    candidate_to_model_corrected=int((~old & new).sum()),
                                    candidate_to_model_regressed=int((old & ~new).sum())))
            summary.append(dict(dataset=path.stem, model=name, label="all", images=len(labels),
                                correct=int((prediction == labels).sum()),
                                candidate_correct=int((candidate == labels).sum()),
                                model_correct=int((prediction == labels).sum()),
                                candidate_to_model_corrected=int(((candidate != labels) & (prediction == labels)).sum()),
                                candidate_to_model_regressed=int(((candidate == labels) & (prediction != labels)).sum())))
        with (args.out / f"{path.stem}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("index", "label", *predictions.keys()))
            writer.writerows((i, int(label), *(int(predictions[name][i]) for name in predictions))
                             for i, label in enumerate(labels))
        for name, score in scores.items():
            per_image.append((path.stem, name, score))
        print(path.stem, {name: int((prediction == labels).sum()) for name, prediction in predictions.items()}, flush=True)
    table(args.out / "summary.csv", summary)
    for dataset, name, score in per_image:
        np.save(args.out / f"{dataset}_{name}_scores.npy", score.astype(np.int16))


if __name__ == "__main__":
    main()
