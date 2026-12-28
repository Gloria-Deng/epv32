"""Fit a small temporal keyword decision to independent training recordings."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from kws_stream_eval import PUBLISHED_PROFILE, score_triggers
from kws_stream import network_score, score_features
from select_kws_events import predict, ranking, trigger_times, window_features


def design(scores, history):
    values = np.asarray([score_features(row) for row in scores.tolist()])
    padded = np.pad(values, ((history - 1, 0), (0, 0)), mode="edge")
    return np.concatenate([padded[offset:offset + len(scores)] for offset in range(history)], axis=1)


def labels(ends, manifest):
    times = np.asarray(ends)
    labels = np.zeros(len(ends), dtype=np.int8)
    for index, clip in enumerate(manifest["clips"]):
        start, end = clip["start_ms"], clip["end_ms"]
        latest = end + 500
        if index + 1 < len(manifest["clips"]):
            latest = min(latest, manifest["clips"][index + 1]["start_ms"] + 99)
        labels[(times >= start + 100) & (times <= latest)] = -1
        first = min(end, max(start + 120, end - 270))
        labels[(times >= first) & (times <= min(latest, end + 260))] = 1
    return labels


def fit(train, labels, history, regularization):
    design_matrix = design(train, history)
    keep = labels >= 0
    estimator = LogisticRegression(C=regularization, class_weight="balanced", max_iter=200)
    estimator.fit(design_matrix[keep] / 16, labels[keep])
    weights = np.rint(estimator.coef_[0] * 64).astype(np.int64)
    return weights, int(round(estimator.intercept_[0] * 1024))


def fit_network(inputs, labels, regularization, seed):
    keep = labels >= 0
    classes = labels[keep]
    sample_weights = len(classes) / (2 * np.bincount(classes)[classes])
    estimator = MLPClassifier(hidden_layer_sizes=(16,), alpha=regularization, batch_size=192,
                              learning_rate_init=0.002, max_iter=90, early_stopping=True,
                              random_state=seed, n_iter_no_change=9)
    with threadpool_limits(limits=2):
        estimator.fit(inputs[keep] / 16, classes, sample_weight=sample_weights)
    weights = np.rint(estimator.coefs_[0] * 64).astype(np.int32)
    bias = np.rint(estimator.intercepts_[0] * 1024).astype(np.int32)
    output = np.rint(estimator.coefs_[1][:, 0] * 64).astype(np.int32)
    output_bias = int(round(estimator.intercepts_[1][0] * 1024))
    return weights, bias, output, output_bias


def profile_settings(margins, holdoffs):
    thresholds = sorted(set(np.percentile(margins, [94, 95, 96, 97, 98, 98.5, 99, 99.3,
                                                      99.5, 99.7, 99.8, 99.9]).astype(int)))
    for strong, delay, offset in product(thresholds, holdoffs, (0, 8, 16, 26)):
        yield dict(weak_margin=int(strong) - offset, strong_margin=int(strong), confirm_windows=2,
                   rearm_windows=1, holdoff_windows=delay)


def events_at(ends, margins, settings):
    weak, strong, delay = (settings[key] for key in ("weak_margin", "strong_margin", "holdoff_windows"))
    active_segment = -1
    next_allowed = 0
    events = []
    margins = np.asarray(margins)
    above = margins >= weak
    eligible = margins >= strong
    eligible[1:] |= above[:-1] & above[1:]
    if settings.get("confirmation_span") == 3:
        eligible[2:] |= above[:-2] & above[2:]
    segments = np.cumsum(~above)
    for index in np.flatnonzero(eligible):
        if index >= next_allowed and segments[index] != active_segment:
            active_segment = segments[index]
            next_allowed = index + delay
            events.append(ends[index])
    return events


def fit_rank(row, mixed_goal, total_goal):
    outcomes = (row["validation"], *row["other_validation"])
    ranks = [ranking(metrics) for metrics in outcomes]
    totals = [value[0] for value in ranks]
    combined = tuple(map(sum, zip(*ranks)))
    if mixed_goal is not None:
        mixed = [sum(group["hits"] for name, group in metrics["target_groups"].items()
                     if name.startswith("mixed/")) for metrics in outcomes]
        margin = min(min(noisy - mixed_goal, total - total_goal)
                     for noisy, total in zip(mixed, totals, strict=True))
        return margin, min(mixed), min(totals), sum(mixed), *combined
    return min(totals), *combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-replay", type=Path, required=True)
    parser.add_argument("--validation-replay", type=Path, required=True)
    parser.add_argument("--second-validation-replay", type=Path)
    parser.add_argument("--extra-validation-replay", type=Path, action="append", default=[])
    parser.add_argument("--bundles", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-negative-budget", type=int, default=9)
    parser.add_argument("--validation-extra-budget", type=int, default=1)
    parser.add_argument("--validation-mixed-goal", type=int, help="rank by the weaker margin over mixed and total hit goals")
    parser.add_argument("--validation-total-goal", type=int, default=67)
    parser.add_argument("--noise-reduction", action="store_true", help="use per-band normalization for every bundle")
    parser.add_argument("--nonlinear", action="store_true", help="fit a 16-unit integer temporal network")
    parser.add_argument("--seed", type=int, default=20261210, help="initialization for the temporal network")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    training = json.loads((args.training_replay / "continuous_manifest.json").read_text(encoding="utf-8"))
    if training["split"] != "training":
        raise ValueError("Expected a training replay")
    development = []
    for path in (args.validation_replay, args.second_validation_replay, *args.extra_validation_replay):
        if path is None:
            continue
        manifest = json.loads((path / "continuous_manifest.json").read_text(encoding="utf-8"))
        if manifest["split"] != "validation":
            raise ValueError("Expected a validation replay")
        development.append((manifest, *window_features(path / "continuous.wav", args.noise_reduction)))
    end_train, x_train = window_features(args.training_replay / "continuous.wav", args.noise_reduction)
    y = labels(end_train, training)
    models = []

    def rank(row):
        return fit_rank(row, args.validation_mixed_goal, args.validation_total_goal)

    for bundle in args.bundles:
        train_scores = predict(bundle, x_train)
        valid = [(manifest, ends, predict(bundle, x)) for manifest, ends, x in development]
        first, end_valid, valid_scores = valid[0]
        fixed = score_triggers(first, trigger_times(end_valid, valid_scores, PUBLISHED_PROFILE["trigger"]))
        best = None
        histories = (2, 3, 4) if args.nonlinear else (1, 2, 3, 4)
        penalties = (0.003, 0.03) if args.nonlinear else (0.05, 0.5)
        for history, regularization in product(histories, penalties):
            windows = [design(scores, history) for _, _, scores in valid]
            if args.nonlinear:
                weights, bias, output, output_bias = fit_network(design(train_scores, history), y, regularization,
                                                                 args.seed)
                margins = [network_score(part, weights, bias, output, output_bias) for part in windows]
                scoring = {"score_network": {"history": history, "weights": weights.tolist(), "bias": bias.tolist(),
                                             "output": output.tolist(), "output_bias": output_bias}}
            else:
                weights, bias = fit(train_scores, y, history, regularization)
                margins = [(part @ weights + bias) // 64 for part in windows]
                scoring = {"score_weights": weights.reshape(history, -1).tolist(), "score_bias": bias}
            holdoffs = (2, 3, 4, 5, 6) if len(development) > 1 else (2, 3, 4)
            for settings in profile_settings(np.concatenate(margins), holdoffs):
                outcomes = []
                for (manifest, ends, _), values in zip(valid, margins):
                    events = events_at(ends, values, settings)
                    false = sum(manifest["negative_start_ms"] <= end <= manifest["negative_ms"] for end in events)
                    if false > args.validation_negative_budget:
                        break
                    outcome = score_triggers(manifest, events)
                    if outcome["mixed_unmatched_triggers"] > args.validation_extra_budget:
                        break
                    outcomes.append(outcome)
                if len(outcomes) != len(valid):
                    continue
                row = {"model": bundle.parent.name + "/" + bundle.name, "regularization": regularization,
                       "history": history, "validation": outcomes[0], "other_validation": outcomes[1:],
                       "published_rule": fixed}
                if best is None or rank(row) > rank(best):
                    row["trigger"] = {**settings, **scoring}
                    best = row
        if best is not None:
            for (manifest, ends, scores), expected in zip(valid, (best["validation"], *best["other_validation"])):
                if score_triggers(manifest, trigger_times(ends, scores, best["trigger"])) != expected:
                    raise RuntimeError("Replay disagrees with the production decision")
            print(best["model"], best["history"], rank(best), flush=True)
            models.append(best)
    selected = max(models, key=rank)
    report = {"hop_ms": 250, "input_ms": 1000, "trigger": selected["trigger"],
              "selected": selected, "candidates": models, "negative_budget": args.validation_negative_budget,
              "extra_budget": args.validation_extra_budget}
    if args.noise_reduction:
        report["noise_reduction"] = True
    if args.nonlinear:
        report["trigger_training_seed"] = args.seed
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
