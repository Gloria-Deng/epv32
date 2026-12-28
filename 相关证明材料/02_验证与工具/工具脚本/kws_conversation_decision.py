"""Fit and check a causal linear keyword decision on AMI conversations."""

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
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from kws_conversation import (MICS, SPLITS, by_device, meeting_index, meeting_words,
                              recordings, score_recording, window_labels)
from kws_data import CLASSES, TARGET_CLASS
from select_kws_events import predict, trigger_times, window_features
from train_kws_trigger import design, events_at, network_score


HISTORY = 3
FEATURES_PER_WINDOW = len(CLASSES) + 2
REGULARIZATION = 0.03
PERCENTILES = (94, 95, 96, 97, 98, 98.5, 99, 99.3, 99.5, 99.7, 99.8, 99.9)
FRESH_MEETING = "IN1007"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_scores(args, split):
    for row, ends, features in recordings(args.cache, split):
        yield row, ends, predict(args.bundle, features)


def fresh_scores(args):
    with ZipFile(args.audio / "ami_public_manual_1.6.2.zip") as archive:
        meetings = meeting_index(archive)
        participants = meetings[FRESH_MEETING]
        used = {person.attrib["global_name"] for split in SPLITS.values()
                for name in split for person in meetings[name]}
        if any(person.attrib["global_name"] in used for person in participants):
            raise ValueError(f"{FRESH_MEETING} shares participants with earlier meetings")
        targets = meeting_words(archive, FRESH_MEETING, participants)
    for mic in MICS:
        filename = f"{FRESH_MEETING}.{mic}.wav"
        wav = args.audio / filename
        if args.fresh_audio is not None and not wav.is_file():
            wav = args.fresh_audio / filename
        ends, features = window_features(wav, noise_reduction=True)
        row = {"meeting": FRESH_MEETING, "microphone": mic, "targets": targets}
        yield row, np.asarray(ends), predict(args.bundle, features)


def published_scores(scores, trigger):
    settings = trigger["score_network"]
    params = [np.asarray(settings[name]) for name in ("weights", "bias", "output", "output_bias")]
    return network_score(design(scores, settings["history"]), *params)


def eligible_times(ends, margins, rule):
    weak = margins >= rule["weak_margin"]
    eligible = margins >= rule["strong_margin"]
    eligible[1:] |= weak[:-1] & weak[1:]
    return ends[eligible]


def inspect_recording(row, ends, scores, trigger, hits):
    target_scores = scores[:, TARGET_CLASS]
    ranks = 1 + (scores > target_scores[:, None]).sum(axis=1)
    first = scores.argmax(axis=1) == TARGET_CLASS
    top_one = score_recording(row, ends, ends[first])["words"]
    top_three = score_recording(row, ends, ends[ranks <= 3])["words"]
    any_window = score_recording(row, ends, ends)["words"]
    eligible = eligible_times(ends, published_scores(scores, trigger), trigger)
    enough_score = score_recording(row, ends, eligible)["words"]
    visible = [word["trigger_ms"] is not None for word in any_window]
    strong = [word["trigger_ms"] is not None for word in enough_score]
    missed = [word["trigger_ms"] is None for word in hits["words"]]
    return {"meeting": row["meeting"], "microphone": row["microphone"], "targets": hits["targets"],
            "has_window": sum(visible), "classifier_first": sum(word["trigger_ms"] is not None for word in top_one),
            "classifier_top_three": sum(word["trigger_ms"] is not None for word in top_three),
            "eligible_without_holdoff": sum(strong), "current_hits": hits["hits"],
            "misses_after_holdoff_or_rearm": sum(a and b for a, b in zip(strong, missed, strict=True))}


def score_comparison(samples, current, candidate, out, prefix):
    rows, original, proposed, diagnostics = [], [], [], []
    for row, ends, scores in samples:
        old = score_recording(row, ends, trigger_times(ends, scores, current))
        new = score_recording(row, ends, trigger_times(ends, scores, candidate))
        original.append(old)
        proposed.append(new)
        diagnostics.append(inspect_recording(row, ends, scores, current, old))
        rows.extend((name, record) for name, record in (("current", old), ("linear", new)))
    groups = {"current": by_device(original), "linear": by_device(proposed)}
    write(out / f"{prefix}_results.json", {"devices": groups, "recordings": [
        {"method": name, **record} for name, record in rows]})
    with (out / f"{prefix}_diagnosis.csv").open("w", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    print(prefix, groups, flush=True)


def fit(args):
    current = read(args.profile)
    train = list(load_scores(args, "train"))
    dev = list(load_scores(args, "development"))
    trigger = current["trigger"]
    baseline = by_device([score_recording(row, ends, trigger_times(ends, scores, trigger))
                          for row, ends, scores in dev])
    caps = {mic: baseline[mic]["false_triggers"] for mic in MICS}
    columns = np.arange(HISTORY * FEATURES_PER_WINDOW) % FEATURES_PER_WINDOW != FEATURES_PER_WINDOW - 1
    train_input = np.concatenate([design(scores, HISTORY)[:, columns] for _, _, scores in train])
    labels = np.concatenate([window_labels(ends, row["targets"]) for row, ends, _ in train])
    keep = labels >= 0
    regression = LogisticRegression(C=REGULARIZATION, class_weight="balanced", max_iter=200)
    with threadpool_limits(limits=2):
        regression.fit(train_input[keep] / 16, labels[keep])
    weights = np.zeros(HISTORY * FEATURES_PER_WINDOW, dtype=np.int64)
    weights[columns] = np.rint(regression.coef_[0] * 64).astype(np.int64)
    bias = int(round(regression.intercept_[0] * 1024))
    margins = [(design(scores, HISTORY) @ weights + bias) // 64 for _, _, scores in dev]
    combined = np.concatenate(margins)
    if args.all_integer_thresholds:

        thresholds = range(int(combined.min()), int(combined.max()) + 18)
    else:
        thresholds = sorted(set(np.percentile(combined, PERCENTILES).astype(int).tolist()))
    trials = []
    for threshold in thresholds:
        rule = {key: trigger[key] for key in ("confirm_windows", "rearm_windows", "holdoff_windows")}
        rule.update(strong_margin=threshold, weak_margin=threshold - 16)
        groups = by_device([score_recording(row, ends, events_at(ends, margin, rule))
                            for (row, ends, _), margin in zip(dev, margins, strict=True)])
        trial = {"rule": rule, "devices": groups,
                 "within_budget": all(groups[mic]["false_triggers"] <= caps[mic] for mic in MICS)}
        trials.append(trial)

    def rank(trial):
        results = trial["devices"]
        excess = [max(0, results[mic]["false_triggers"] - caps[mic]) for mic in MICS]
        return (-max(excess), -sum(excess), sum(row["hits"] for row in results.values()),
                min(row["hits"] for row in results.values()), -sum(row["false_triggers"] for row in results.values()))

    chosen = max(trials, key=rank)
    candidate = {**chosen["rule"],
                 "score_weights": weights.reshape(HISTORY, FEATURES_PER_WINDOW).tolist(), "score_bias": bias}
    for (row, ends, scores), margin in zip(dev, margins, strict=True):
        if trigger_times(ends, scores, candidate) != events_at(ends, margin, chosen["rule"]):
            raise RuntimeError(f"Linear decision timing differs for {row['meeting']} {row['microphone']}")
    write(args.out / "candidate_profile.json", {**current, "trigger": candidate})
    write(args.out / "development_selection.json", {"training_positive_windows": int((labels == 1).sum()),
          "training_negative_windows": int((labels == 0).sum()), "caps": caps, "trials": trials,
          "selected": chosen["rule"], "meets_budget": chosen["within_budget"],
          "thresholds": "all_integers" if args.all_integer_thresholds else "percentiles"})
    score_comparison(dev, trigger, candidate, args.out, "development")


def evaluate(args):
    current = read(args.profile)["trigger"]
    candidate = read(args.out / "candidate_profile.json")["trigger"]
    samples = fresh_scores(args) if args.split == "fresh" else load_scores(args, "test")
    score_comparison(samples, current, candidate, args.out, args.split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--all-integer-thresholds", action="store_true",
                        help="include every integer threshold through zero triggers in development")
    parser.add_argument("--split", choices=("test", "fresh"), default="test")
    parser.add_argument("--audio", type=Path, help="AMI annotations directory for fresh evaluation")
    parser.add_argument("--fresh-audio", type=Path, help="optional directory of additional IN1007 recordings")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (fit if args.mode == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
