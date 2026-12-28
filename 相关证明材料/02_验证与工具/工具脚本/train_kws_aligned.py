"""Fit an integer local yes detector from word-aligned AMI speech."""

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
from zipfile import ZipFile

import numpy as np

from kws_conversation import MICS, by_device, meeting_index, score_recording
from kws_data import FRAME_HOP, FRAME_LEN, INPUT_SCALE, SAMPLE_RATE, TARGET_CLASS, StreamingLogMel
from kws_model import (BIAS_NAMES, MULT_NAMES, SHIFT_NAMES, WEIGHT_NAMES, forward_int8,
                       load_float_model, quantize_state, state_from_torch)
from kws_stream import pcm_windows
from select_kws_events import trigger_times
from train_kws import load_quant_bundle
from train_kws_temporal import GROUPS, margins, words_for, write_data
from train_kws_trigger import events_at


FRESH = ("ES2004b", "TS3009b")
SPLITS = {name: GROUPS[name] for name in ("train", "development")}
SPLITS["fresh"] = FRESH
ADDITIONAL_PREVIOUS = ("EN2001a", "EN2002b", "EN2002d")
FRAMES = np.arange(19, 28)
FRAME_OFFSETS = (FRAMES * FRAME_HOP + FRAME_LEN // 2) * 1000 / SAMPLE_RATE - 1000
STARTS = ("meeting", "commands")
SCORE_UNIT = 16
TRAIN_SEED = 20261241


def annotations(path, split):
    with ZipFile(path) as archive:
        index = meeting_index(archive)
        excluded = {name for meetings in GROUPS.values() for name in meetings}.union(ADDITIONAL_PREVIOUS)
        if split == "fresh":
            excluded_people = {person.attrib["global_name"] for name in excluded for person in index[name]}
            fresh_people = [person.attrib["global_name"] for name in FRESH for person in index[name]]
            if excluded_people.intersection(fresh_people) or len(set(fresh_people)) != len(fresh_people):
                raise ValueError("Fresh meetings share speakers with earlier meetings")
        for name in SPLITS[split]:
            targets, near = words_for(archive, index, name)
            people = sorted(person.attrib["global_name"] for person in index[name])
            yield name, targets, near, people


def prepare(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    for name in SPLITS[args.split]:
        if args.meeting and args.meeting != name:
            continue
        for mic in MICS:
            take = f"{name}.{mic}"
            dest = args.cache / f"{take}.npz"
            if dest.is_file():
                continue
            wav = next(folder / f"{take}.wav" for folder in args.audio if (folder / f"{take}.wav").is_file())
            extractor = StreamingLogMel(SAMPLE_RATE // 4, noise_reduction=True)
            ends, features = zip(*((end * 1000 // SAMPLE_RATE, extractor.features(end, pcm))
                                   for end, pcm in pcm_windows(wav)))
            np.savez(dest, ends=np.asarray(ends), features=np.stack(features))
            print(take, len(ends), flush=True)


def recordings(cache, annotation_path, split):
    for name, targets, near, speakers in annotations(annotation_path, split):
        for mic in MICS:
            with np.load(cache / f"{name}.{mic}.npz") as data:
                yield (dict(meeting=name, microphone=mic, targets=targets, speakers=speakers),
                       data["ends"], data["features"], near)


def annotation_masks(ends, targets, near):
    centers = ends[:, None] + FRAME_OFFSETS
    positive = np.zeros(centers.shape, dtype=bool)
    ambiguous = np.zeros(centers.shape, dtype=bool)
    lexical = np.zeros(len(ends), dtype=bool)
    for word in targets:
        start, stop = word["start_ms"], word["end_ms"]
        first = np.searchsorted(ends, start - 160)
        last = np.searchsorted(ends, stop + 620, side="right")
        nearby = centers[first:last]
        midpoint = (start + stop) / 2
        tolerance = np.clip((stop - start) / 3, 55, 100)
        acceptable_window = (ends[first:last] >= start + 100) & (ends[first:last] <= stop + 500)
        positive[first:last] |= (abs(nearby - midpoint) <= tolerance) & acceptable_window[:, None]
        ambiguous[first:last] |= (nearby >= start - 135) & (nearby <= stop + 135)
    for start, stop, _ in near:
        first = np.searchsorted(ends, start + 50)
        last = np.searchsorted(ends, stop + 400, side="right")
        lexical[first:last] = True
    return positive, ~ambiguous, lexical


def integer_forward(features, weights, head=None):
    scores = []
    for first in range(0, len(features), 256):
        x = features[first:first + 256]
        logits, layers = forward_int8(x, weights)
        if head is None:
            scores.append(logits)
            continue
        frames = layers["pw2"]
        values = np.full((len(x), len(FRAMES)), int(head["bias"]), dtype=np.int32)
        for index, weight in enumerate(head["weight"]):
            values += frames[:, FRAMES + index - 1].astype(np.int32) @ weight.astype(np.int32)
        scores.append((values.max(axis=1) + (1 << (int(head["shift"]) - 1))) >> int(head["shift"]))
    return np.concatenate(scores)


def training_data(args, current):
    rng = np.random.default_rng(241204)
    batches, counts, calibration = [], [], []
    for row, ends, x, near in recordings(args.cache, args.annotations, "train"):
        positive, negative, lexical = annotation_masks(ends, row["targets"], near)
        raw = integer_forward(x, current)
        safe = np.flatnonzero(negative.all(axis=1))
        hard = safe[np.argsort(margins(raw[safe]), kind="stable")[-1800:]]
        lexical = safe[lexical[safe]]
        random = rng.choice(safe, min(1400, len(safe)), replace=False)
        selected = np.unique(np.concatenate((np.flatnonzero(positive.any(axis=1)), hard, lexical, random)))
        batches.append((x[selected], positive[selected], negative[selected]))
        counts.append(dict(meeting=row["meeting"], microphone=row["microphone"], speakers=row["speakers"],
                           targets=len(row["targets"]), positive_windows=int(positive.any(axis=1).sum()),
                           background_windows=int((~positive[selected].any(axis=1)).sum()),
                           near_word_windows=len(lexical)))
        calibration.append(x[rng.choice(len(x), 256, replace=False)])
    return tuple(np.concatenate(rows) for rows in zip(*batches)), np.concatenate(calibration), counts


def train(initial, data, seed):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    model = load_float_model(initial)
    model.train()
    head = nn.Conv1d(16, 1, kernel_size=3)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, :, 1] = model.fc.weight[TARGET_CLASS].reshape(-1, 16).mean(dim=0) / 4
        head.bias.fill_(-1)
    optimizer = torch.optim.AdamW([
        {"params": [*model.conv1.parameters(), *model.block1.parameters(), *model.block2.parameters()],
         "lr": 0.0015},
        {"params": head.parameters(), "lr": 0.004},
    ], weight_decay=0.003)
    x, positive, negative = (torch.from_numpy(value) for value in data)
    x = x.transpose(1, 2)
    positive_window = positive.any(dim=1)
    pos_idx = torch.where(positive_window)[0]
    neg_idx = torch.where(~positive_window)[0]
    sampler = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(18):
        steps = []
        for neg_batch in neg_idx[torch.randperm(len(neg_idx), generator=sampler)].split(144):
            pos_batch = pos_idx[torch.randint(len(pos_idx), (48,), generator=sampler)]
            chosen = torch.cat((pos_batch, neg_batch))
            frames = model.block2(model.block1(model.conv1(x[chosen].float() * INPUT_SCALE).relu()))
            logits = head(frames).squeeze(1)[:, FRAMES[0] - 1:FRAMES[-1]]
            local_best = logits[:len(pos_batch)].masked_fill(~positive[pos_batch], -1e4).amax(dim=1)
            background = negative[chosen]
            rejects = logits.masked_fill(~background, -1e4).amax(dim=1)
            loss = (F.softplus(-local_best).mean() + F.softplus(rejects[len(pos_batch):]).mean()
                    + 0.35 * F.softplus(rejects[:len(pos_batch)]).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps.append(float(loss.detach()))
        losses.append(float(np.mean(steps)))
        print(f"{seed} epoch {epoch + 1}: {losses[-1]:.5f}", flush=True)
    return model, head, losses


def quantized(model, head, calibration):
    state = state_from_torch(model)
    weights = quantize_state(state, calibration)


    real_head = head.weight.detach().numpy()[0].T * float(weights["pw2_scale"])
    shift = max(1, int(np.floor(np.log2(127 / (np.abs(real_head).max() * SCORE_UNIT)))))
    quant_factor = SCORE_UNIT << shift
    return weights, {"weight": np.rint(real_head * quant_factor).astype(np.int8),
                     "bias": int(round(float(head.bias.detach()[0]) * quant_factor)), "shift": shift}


def save_model(directory, weights, head):
    names = (*WEIGHT_NAMES, *BIAS_NAMES, *MULT_NAMES, *SHIFT_NAMES)
    np.savez(directory / "integer_model.npz", **{name: weights[name] for name in names},
             **{f"local_{name}": value for name, value in head.items()})


def load_model(path):
    with np.load(path) as saved:
        weights = {name: saved[name] for name in (*WEIGHT_NAMES, *BIAS_NAMES, *MULT_NAMES, *SHIFT_NAMES)}
        for short in MULT_NAMES:
            weights[short[:-2] + "_multiplier"] = weights[short]
        head = {name: saved[f"local_{name}"] for name in ("weight", "bias", "shift")}
    return weights, head


def report(rows, rule, original=False):
    trigger = trigger_times if original else events_at
    details = [score_recording(row, ends, trigger(ends, score, rule)) for row, ends, score in rows]
    return {"devices": by_device(details), "recordings": details}


def ranking(devices):
    hits = [devices[mic]["hits"] for mic in MICS]
    return sum(hits), min(hits), -sum(devices[mic]["false_triggers"] for mic in MICS)


def tune(rows, caps):
    scores = np.concatenate([score for _, _, score in rows])
    strong_values = range(int(np.percentile(scores, 90)), int(scores.max()) + 2)
    best = None
    for strong, gap, delay in product(strong_values, (0, 4, 8, 16), (3, 5)):
        rule = dict(weak_margin=strong - gap, strong_margin=strong, confirm_windows=2,
                    rearm_windows=1, holdoff_windows=delay)
        devices = report(rows, rule)["devices"]
        if any(devices[mic]["false_triggers"] > caps[mic] for mic in MICS):
            continue
        rank = ranking(devices)
        if best is None or rank > best[0]:
            best = (rank, rule)
    return best[1]


def scored(rows, weights, head=None):
    return [(row, ends, integer_forward(x, weights, head)) for row, ends, x, _ in rows]


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    current, _, _ = load_quant_bundle(args.current)
    profile = json.loads((args.current / "trigger_profile.json").read_text(encoding="utf-8"))
    data, calibration, counts = training_data(args, current)
    write_data(args.out / "training_samples.json", counts)
    dev = list(recordings(args.cache, args.annotations, "development"))
    existing = report(scored(dev, current), profile["trigger"], original=True)
    write_data(args.out / "development_current.json", existing)
    caps = {mic: existing["devices"][mic]["false_triggers"] for mic in MICS}
    print("Training samples", data[0].shape[0], "caps", caps, flush=True)
    candidates = {}
    for name, initial in zip(STARTS, (args.current / "model.pt", args.commands)):
        directory = args.out / name
        directory.mkdir(exist_ok=True)
        model, head, losses = train(initial, data, TRAIN_SEED)
        weights, integer_head = quantized(model, head, calibration)
        save_model(directory, weights, integer_head)
        weights, integer_head = load_model(directory / "integer_model.npz")
        rows = scored(dev, weights, integer_head)
        rule = tune(rows, caps)
        details = report(rows, rule)
        write_data(directory / "development.json", details)
        candidates[name] = dict(seed=TRAIN_SEED, initialization=initial.parent.name, rule=rule,
                                devices=details["devices"], epoch_losses=losses)
        print(name, rule, details["devices"], flush=True)
    selected = max(STARTS, key=lambda name: ranking(candidates[name]["devices"]))
    write_data(args.out / "selection.json", dict(selected=selected, caps=caps, current=existing["devices"],
                                                candidates=candidates))


def evaluate(args):
    selection = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
    current, _, _ = load_quant_bundle(args.current)
    profile = json.loads((args.current / "trigger_profile.json").read_text(encoding="utf-8"))
    rows = list(recordings(args.cache, args.annotations, "fresh"))
    for name in ("current", *STARTS):
        if name == "current":
            outcome = report(scored(rows, current), profile["trigger"], original=True)
        else:
            weights, head = load_model(args.out / name / "integer_model.npz")
            outcome = report(scored(rows, weights, head), selection["candidates"][name]["rule"])
        write_data(args.out / f"fresh_{name}.json", outcome)
        print(name, outcome["devices"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    task = tasks.add_parser("prepare")
    task.add_argument("--audio", nargs="+", type=Path, required=True)
    task.add_argument("--split", choices=SPLITS, required=True)
    task.add_argument("--meeting")
    task.set_defaults(run=prepare)
    task = tasks.add_parser("fit")
    task.add_argument("--commands", type=Path, required=True)
    task.set_defaults(run=fit)
    task = tasks.add_parser("evaluate")
    task.set_defaults(run=evaluate)
    for task in tasks.choices.values():
        task.add_argument("--cache", type=Path, required=True)
    for name in ("fit", "evaluate"):
        task = tasks.choices[name]
        task.add_argument("--annotations", type=Path, required=True)
        task.add_argument("--current", type=Path, required=True)
        task.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
