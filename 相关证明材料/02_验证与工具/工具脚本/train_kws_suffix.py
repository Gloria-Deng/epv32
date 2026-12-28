"""Fit a compact ordered-band detector with the current continuous trigger."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from itertools import product
import json
from pathlib import Path
from shutil import copy2

import numpy as np

from kws_conversation import MICS
from kws_data import TARGET_CLASS, read_wav_pcm16
from kws_suffix import apply_suffix, load_suffix, suffix_score, timed_levels
from train_kws_phases import (SEEDS, current_score, labels_for, parts, residual_rows, summaries,
                              takes, tune)
from train_kws_temporal import write_data
from train_kws_trigger import design


def prepare(args, split):
    args.suffix.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.cache / "meetings.json").read_text())
    for room, mic in takes(meta[split]):
        name = f"{room['meeting']}.{mic}"
        dest = args.suffix / f"{name}.npy"
        if dest.exists():
            continue
        path = next(path / f"{name}.wav" for path in args.audio if (path / f"{name}.wav").is_file())
        with np.load(args.cache / f"{name}.npz") as source:
            ends = source["ends"]
        np.save(dest, timed_levels(read_wav_pcm16(path), ends), allow_pickle=False)
        print(name, len(ends), flush=True)


def items(args, split):
    for row, ends, original, *_ in parts(args.cache, split):
        yield row, ends, original, np.load(args.suffix / f"{row['meeting']}.{row['microphone']}.npy")


def select(args, profile):
    rng = np.random.default_rng(951204)
    rows = []
    for row, ends, scores, features in items(args, "train"):
        positive, negative, lexical = labels_for(row, ends)
        candidates = np.flatnonzero(negative)
        similarity = current_score(scores, profile)[candidates]
        strong = candidates[np.argsort(similarity)[-2300:]]
        hard = np.flatnonzero(negative & lexical)
        sample = rng.choice(candidates, min(1200, len(candidates)), replace=False)
        keep = np.unique(np.r_[np.flatnonzero(positive.any(1)), strong, hard, sample])
        rows.append((features[keep], positive[keep]))
    return tuple(map(np.concatenate, zip(*rows)))


def train(data, seed):
    import torch
    from torch import nn
    from torch.nn.functional import softplus
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    detector = nn.Linear(4, 1)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=0.003, weight_decay=0.005)
    x = torch.from_numpy(data[0]).float() / 8
    labels = torch.from_numpy(data[1])
    positives = torch.where(labels.any(1))[0]
    negatives = torch.where(~labels.any(1))[0]
    for _ in range(7):
        for ids in negatives[torch.randperm(len(negatives), generator=generator)].split(256):
            pos = positives[torch.randint(len(positives), (64,), generator=generator)]
            result = detector(x[torch.cat((pos, ids))]).squeeze(2)
            hit = result[:len(pos)].masked_fill(~labels[pos], -1e4).amax(1)
            false = result[len(pos):].amax(1)
            loss = softplus(-hit).mean() + softplus(false).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    weights = detector.weight.detach().numpy().ravel() / 8 * 24
    shift = int(np.clip(np.floor(np.log2(127 / max(0.01, np.abs(weights).max()))), 0, 12))
    bias = round(float(detector.bias.detach()[0]) * (24 << shift))
    return dict(weights=np.rint(weights * (1 << shift)).astype(np.int32), bias=bias, shift=shift)


def prepared(records, model, profile):
    net = profile["trigger"]["score_network"]
    weights = np.asarray(net["weights"], dtype=np.int32)
    size = net["history"]
    effect = weights.reshape(size, 14, -1)[:, [TARGET_CLASS, 12, 13]].sum(axis=1)
    output = np.asarray(net["output"], dtype=np.int32)
    bias = np.asarray(net["bias"], dtype=np.int32)
    for row, ends, base, features in records:
        raw = suffix_score(features, model["weights"], model["bias"], model["shift"])
        yield row, ends, base, design(base, size) @ weights + bias, raw, effect, output, net["output_bias"]


def export_bundle(source, dest, profile, model, trigger, development):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("quant.json", "quantized.npz", "model.pt"):
        copy2(source / name, dest / name)
    write_data(dest / "suffix_model.json", model)
    trigger = {**trigger, "score_network": profile["trigger"]["score_network"]}
    write_data(dest / "trigger_profile.json", {**profile, "spectral_suffix": True, "trigger": trigger})
    write_data(dest / "development.json", development)


def fit(args, profile):
    args.out.mkdir(parents=True, exist_ok=True)
    train_data = select(args, profile)
    development = list(items(args, "development"))
    current = summaries([(r, e, s) for r, e, s, _ in development], profile["trigger"], base=True)
    caps = {mic: score["false_triggers"] for mic, score in current["devices"].items()}
    positives = int(train_data[1].any(1).sum())
    write_data(args.out / "training.json", dict(windows=len(train_data[0]), positives=positives, false_limits=caps))
    write_data(args.out / "development_current.json", current)
    print("training", len(train_data[0]), positives, caps, flush=True)
    for seed in SEEDS:
        model = train(train_data, seed)
        features = list(prepared(development, model, profile))
        choice = None
        for strength, anchor in product((0, 1, 2, 3, 4), (-48, -32, -16, 0)):
            conf = dict(residual_shift=strength, residual_centre=anchor)
            rows = list(residual_rows(features, conf))
            trigger = tune(rows, caps)
            result = summaries(rows, trigger)
            hits = [result["devices"][mic]["hits"] for mic in MICS]
            rank = (sum(hits), min(hits), -sum(result["devices"][mic]["false_triggers"] for mic in MICS))
            if choice is None or rank > choice[0]:
                choice = rank, conf, trigger, result
        _, conf, trigger, result = choice
        integer_model = {**model, **conf, "weights": model["weights"].tolist()}
        export_bundle(args.bundle, args.out / f"suffix_{seed}", profile, integer_model, trigger, result)
        print(seed, result["devices"], flush=True)


def check(args, profile):
    recordings = list(items(args, args.split))
    current = summaries([(r,e,s) for r,e,s,_ in recordings], profile["trigger"], base=True)
    write_data(args.out / "current_test.json", current)
    print("current", current["devices"], flush=True)
    for seed in SEEDS:
        folder = args.out / f"suffix_{seed}"
        model = load_suffix(folder)
        trigger = json.loads((folder / "trigger_profile.json").read_text())["trigger"]
        scored = [(row, ends, apply_suffix(base, features, model)) for row, ends, base, features in recordings]
        result = summaries(scored, trigger, base=True)
        write_data(folder / "test.json", result)
        print(seed, result["devices"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare","fit","evaluate"))
    for name in ("cache","bundle","suffix","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--split", default="test")
    cli.add_argument("--audio", type=Path, nargs="+", default=[])
    args = cli.parse_args()
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    if args.stage == "prepare":
        prepare(args,args.split)
    elif args.stage == "fit":
        fit(args,profile)
    else:
        check(args,profile)


if __name__ == "__main__":
    main()
