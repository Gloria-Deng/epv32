"""Compare a centre mean with the existing 10 × 10 quadrant features."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autotile.parser import load_model
from eval_cifar_flip import margins
from train_cifar_int8 import forward_int8, pick_layer_shift, requant_int8
from train_cifar_quadrants import split_indices, write_csv
from train_cifar_retrained import dataset
from cifar_quadrants import int8_parameters, load_head, quadrant_features


def activations(pixels, model):
    params = int8_parameters(load_model(str(model / "cifar_int8.h"), ".").graph)
    return np.concatenate([forward_int8(part.numpy(), params, want_layers=True)[1]["l2"]
                           for part in pixels.split(256)])


def inputs(layer, centre):
    pooled = quadrant_features(layer, include_mean=True)
    if not centre:
        return pooled
    inner = layer[:, 2:4, 2:4]
    means = (inner.sum(axis=(1, 2), dtype=np.int32) + 2) // 4
    return np.concatenate((pooled, means), axis=1)


def int_head(net, calibration):
    weight = net.weight.detach().numpy() / 32
    bias = net.bias.detach().numpy()
    scale = np.abs(weight).max(axis=1) / 127
    wq = np.rint(weight / scale[:, None]).astype(np.int8)
    bq = np.rint(bias / scale).astype(np.int32)
    acc = calibration.astype(np.int32) @ wq.astype(np.int32).T + bq
    out_scale = np.abs(acc * scale).max() / 127
    shift, multiplier, _ = pick_layer_shift(scale / out_scale, "region head")
    return wq, bq, multiplier, shift


def scores(features, head):
    wq, bq, multiplier, shift = head
    acc = features.astype(np.int32) @ wq.astype(np.int32).T + bq
    return requant_int8(acc, multiplier, shift, 0)


def classify(first, flipped, mirror_limit):
    gap = margins(first.astype(np.int16))
    cutoff = max(threshold for threshold in range(-1, int(gap.max()) + 1)
                 if np.count_nonzero(gap <= threshold) <= mirror_limit)
    mirror = gap <= cutoff
    preds = np.where(mirror[:, None], first.astype(np.int16) + flipped, first).argmax(axis=1)
    return preds, cutoff, int(mirror.sum())


def train(first, flipped, targets, train_ids, val_ids, seed, epochs, mirror_limit):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ordinary, mirrored = (torch.from_numpy(features.astype(np.float32)) / 32 for features in (first, flipped))
    net = nn.Linear(first.shape[1], 10)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        for batch in train_ids[torch.randperm(len(train_ids), generator=gen)].split(512):
            use_flip = torch.rand(len(batch), generator=gen) < 0.5
            batch_inputs = torch.where(use_flip[:, None], mirrored[batch], ordinary[batch])
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(batch_inputs), targets[batch]).backward()
            optimizer.step()
        schedule.step()
    head = int_head(net, first[train_ids[:2048]])
    preds, threshold, mirrors = classify(scores(first[val_ids], head), scores(flipped[val_ids], head), mirror_limit)
    return head, preds, threshold, mirrors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--models", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    pixels, targets = dataset(args.train, 10, dtype=np.float64)
    val, train_ids = split_indices(len(targets))
    labels = targets[val].numpy()
    summaries, results = [], []
    for index, model in enumerate(args.models, 1):
        original, mirror = activations(pixels, model), activations(pixels.flip(-1), model)
        legacy = load_head(model / "cifar_quadrants.npz")
        original_features, mirror_features = (inputs(layers, False) for layers in (original, mirror))
        first = scores(original_features[val], legacy)
        extra = scores(mirror_features[val], legacy)
        mirror_limit = int((margins(first.astype(np.int16)) <= 5).sum())
        previous, _, _ = classify(first, extra, mirror_limit)
        print(index, "published", int((previous == labels).sum()), mirror_limit, flush=True)
        summaries.append((index, "published", int((previous == labels).sum()), 5, mirror_limit, 0, 0))
        for name, centre, limit in (("control", False, mirror_limit), ("centre", True, int(mirror_limit * .96))):
            a, b = (inputs(layers, centre) for layers in (original, mirror))
            head, preds, cut, mirrors = train(a, b, targets, train_ids, val, 20261220 + index, args.epochs, limit)
            ok, before = preds == labels, previous == labels
            row = (index, name, int(ok.sum()), cut, mirrors, int((ok & ~before).sum()), int((~ok & before).sum()))
            summaries.append(row)
            results.extend(zip([index] * len(val), [name] * len(val), val.tolist(), labels, previous, preds))
            wq, bq, multiplier, shift = head
            np.savez(args.out / f"init{index}_{name}.npz", weights=wq, bias=bq, multiplier=multiplier, shift=shift)
            print(*row, flush=True)
    write_csv(args.out / "validation.csv", ("initial", "head", "correct", "mirror_threshold", "mirrors",
              "corrected", "regressed"), summaries)
    write_csv(args.out / "predictions.csv", ("initial", "head", "index", "label", "published", "prediction"), results)


if __name__ == "__main__":
    main()
