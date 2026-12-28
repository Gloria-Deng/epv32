"""Compare uniform and late-dense acoustic frames using matched starts and training."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from kws_data import RETAINED_SHORT_REPLY, SHORT_REPLY_FRAMES
from kws_model import quantize_state
from train_kws import load_quant_bundle, write_quant_bundle
from train_kws_acoustic import (LAYOUTS, acoustic_fit, add_short_examples, command_changes, load_set,
                                score_set, train_examples)
from train_kws_temporal import write_data


LAYOUTS["short-reply"] = SHORT_REPLY_FRAMES
LAYOUTS["retained-short-reply"] = RETAINED_SHORT_REPLY


def rank(before, candidate):
    command = command_changes(before["command"], candidate["command"])
    rooms = {}
    for base, new in zip(before["meeting"], candidate["meeting"], strict=True):
        room = rooms.setdefault(base["room"], dict(hit_change=0, short_change=0, false_change=0))
        room["hit_change"] += new["hits"] - base["hits"]
        room["false_change"] += new["false_triggers"] - base["false_triggers"]
        room["short_change"] += sum((new["trigger_ms"] is not None) - (old["trigger_ms"] is not None)
                                    for old, new in zip(base["words"], new["words"], strict=True)
                                    if old["end_ms"] - old["start_ms"] <= 275)
    excess = sum(max(0, room["false_change"]) for room in rooms.values())
    penalty = sum(max(0, -hit) + 2 * max(0, -mix) + 2 * max(0, false) + 4 * max(0, extra)
                  for hit, mix, false, extra in command)
    gains = sum(room["short_change"] for room in rooms.values())
    total = sum(room["hit_change"] for room in rooms.values())
    false = sum(room["false_change"] for room in rooms.values())
    return (-penalty, -excess, gains, total, -false), dict(rooms=rooms, command=command)


def audio_paths(args, plan):
    usable = {}
    for folder in args.audio:
        for path in folder.glob("*.Array1-01.wav"):
            usable.setdefault(path.name, path.parent)
    if args.fit_only:
        meetings = plan["ami"]["train"] + plan["ami"]["development"]
    else:
        meetings = sum(plan["ami"].values(), [])
    return list(dict.fromkeys(usable[f"{name}.Array1-01.wav"] for name in meetings))


def fit(args, profile, reference, features, labels):
    for layout in args.layouts:
        config = SimpleNamespace(**vars(args), layout=layout, paired_distill=False)
        training = load_set(config, "train", layout, reference)
        samples, counts = train_examples(training, profile, distant_short=True)
        del training
        write_data(args.out / f"sample_counts_{layout}.json", counts)
        config.out = args.out / layout
        config.out.mkdir(exist_ok=True)
        add_short_examples(config, reference, samples)
        development = load_set(config, "development", layout, reference)
        baseline = score_set(development, reference, profile, reference=True)
        write_data(config.out / "original.json", baseline)
        calibration = np.concatenate([samples[key]["x"][::47, -1] for key in ("command", "meeting")])
        for seed in (20261205, 20261206):
            choices = []
            best = None
            for epoch, state, start in acoustic_fit(samples, reference, profile, layout,
                                                    args.epochs, args.threads, command_focus=True,
                                                    seed=seed, distant_short=True):
                for mix in (.25, .50, 1.):
                    blended = {key: start[key] + (value - start[key]) * mix for key, value in state.items()}
                    weights = quantize_state(blended, calibration, scale_reference=reference)
                    outcome = score_set(development, weights, profile)
                    order, detail = rank(baseline, outcome)
                    row = dict(seed=seed, layout=layout, epoch=epoch, weight_blend=mix, order=order, **detail)
                    choices.append(row)
                    print(row, flush=True)
                    if best is None or order > best:
                        best = order
                        folder = config.out / str(seed)
                        write_quant_bundle(folder, weights, features, labels, "meeting-short-reply-sampling")
                        write_data(folder / "trigger_profile.json", {**profile, "standard_mel": LAYOUTS[layout]})
                        write_data(folder / "development.json", outcome)
                        write_data(folder / "selection.json", row)
            write_data(config.out / f"choices_{seed}.json", choices)


def evaluate(args, profile, reference):
    tests = load_set(args, "test", "original", reference)
    results = {"official": score_set(tests, reference, profile, reference=True)}
    for layout in args.layouts:
        tests = load_set(args, "test", layout, reference)
        for seed in (20261205, 20261206):
            name = f"{layout}/{seed}"
            weights, _, _ = load_quant_bundle(args.out / name)
            results[name] = score_set(tests, weights, profile)
            print(name, rank(results["official"], results[name]), flush=True)
    write_data(args.out / "independent.json", results)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ami", "meeting-plan", "bundle", "out", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("audio", "command-train", "command-dev", "command-test"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--layouts", choices=LAYOUTS, nargs="+", default=("original", "short-reply"))
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    args.icsi = None
    plan = json.loads(args.meeting_plan.read_text(encoding="utf-8"))
    args.audio = audio_paths(args, plan)
    reference, features, labels = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    if args.fit_only:
        fit(args, profile, reference, features, labels)
    else:
        evaluate(args, profile, reference)


if __name__ == "__main__":
    main()
