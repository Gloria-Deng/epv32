"""Select continuous keyword settings on development audio and compare board replays."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from kws_data import SAMPLE_RATE, TARGET_CLASS, features_from_pcm
from kws_model import forward_int8
from kws_stream_eval import HOP_MS, PUBLISHED_PROFILE, captured_windows, match_targets, score_triggers
from kws_stream import KeywordTrigger, pcm_windows
from train_kws import load_quant_bundle


def window_features(wav, noise_reduction=False, *, standard_mel=False):
    ends, features = zip(*((end * 1000 // SAMPLE_RATE, features_from_pcm(pcm, noise_reduction,
                                                                          standard_mel=standard_mel))
                           for end, pcm in pcm_windows(wav, HOP_MS)))
    return ends, np.stack(features)


def predict(bundle, features):
    model, _, _ = load_quant_bundle(bundle)
    return np.concatenate([forward_int8(features[start:start + 128], model, want_layers=False)[0]
                           for start in range(0, len(features), 128)])


def trigger_times(ends, scores, settings):
    trigger = KeywordTrigger(**settings)
    return [end for end, output in zip(ends, scores.tolist(), strict=True) if trigger.update(output)]


def threshold_candidates(ends, scores):
    values = scores.astype(np.int16)
    margins = values[:, TARGET_CLASS] - np.delete(values, TARGET_CLASS, axis=1).max(axis=1)
    minimums = (None, 0, 4, 8, 12)
    by_minimum = {value: margins.tolist() if value is None else
                  np.where(values[:, TARGET_CLASS] >= value, margins, -256).tolist() for value in minimums}
    for weak, strong, confirm, rearm in product(
        (-3, 0, 2, 4, 6, 8, 11, 14), (4, 6, 9, 12, 16, 21, 28, 36, None), (1, 2), (1, 2)
    ):
        if strong is not None and (strong <= weak or confirm == 1):
            continue
        for minimum, holdoff in product(minimums, (0, 3, 4)):
            settings = dict(weak_margin=weak, strong_margin=strong, confirm_windows=confirm, rearm_windows=rearm,
                            minimum_score=minimum, holdoff_windows=holdoff)
            positives = negatives = next_allowed = 0
            active = False
            events = []
            for index, margin in enumerate(by_minimum[minimum]):
                if margin >= weak:
                    positives += 1
                    negatives = 0
                else:
                    negatives += 1
                    positives = 0
                    if negatives >= rearm:
                        active = False
                if (not active and index >= next_allowed
                        and (positives >= confirm or (strong is not None and margin >= strong))):
                    active = True
                    next_allowed = index + holdoff
                    events.append(ends[index])
            yield settings, events


def ranking(result):
    return (result["target_hits"], -result["negative_triggers"], -result["mixed_unmatched_triggers"],
            -(result["p95_detection_from_clip_start_ms"] or 0))


def select(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["split"] != "validation":
        raise ValueError("Select models only on the validation replay")
    ends, features = window_features(args.wav)
    if ends != tuple(range(manifest["window_ms"], manifest["audio_ms"] + 1, HOP_MS)):
        raise ValueError("Validation WAV and times differ")
    published_scores = predict(args.published, features)
    published = score_triggers(manifest, trigger_times(ends, published_scores, PUBLISHED_PROFILE["trigger"]))
    best = None
    rows = []
    for candidate in args.candidates:
        scores = predict(candidate, features)
        fixed = score_triggers(manifest, trigger_times(ends, scores, PUBLISHED_PROFILE["trigger"]))
        choices = []
        for settings, events in threshold_candidates(ends, scores):
            false = sum(manifest["negative_start_ms"] <= t <= manifest["negative_ms"] for t in events)
            if false > args.false_budget:
                continue
            outcome = score_triggers(manifest, events)
            if outcome["mixed_unmatched_triggers"] <= args.mixed_budget:
                choices.append((settings, outcome))
        tuned = max(choices, key=lambda row: ranking(row[1]), default=None)
        row = {"candidate": candidate.parent.name + "/" + candidate.name, "published_rule": fixed}
        if tuned is not None:
            settings, outcome = tuned
            if score_triggers(manifest, trigger_times(ends, scores, settings)) != outcome:
                raise RuntimeError("Selected thresholds differed in the streaming implementation")
            row.update(trigger=settings, calibrated=outcome)
            if best is None or ranking(outcome) > ranking(best["calibrated"]):
                best = row
        rows.append(row)
        tuned_message = (f"{tuned[1]['target_hits']}/{tuned[1]['negative_triggers']}/"
                         f"{tuned[1]['mixed_unmatched_triggers']}") if tuned else "no eligible profile"
        print(f"{row['candidate']}: fixed {fixed['target_hits']}/{fixed['negative_triggers']}/"
              f"{fixed['mixed_unmatched_triggers']}, calibrated {tuned_message}", flush=True)
    if best is None:
        raise ValueError("No candidate met the validation false-trigger budget")
    report = {"hop_ms": HOP_MS, "input_ms": 1000, "false_budget": args.false_budget,
              "mixed_budget": args.mixed_budget, "trigger": best["trigger"], "selected": best,
              "published": published, "candidates": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    runs = []
    expected = list(range(manifest["window_ms"], manifest["audio_ms"] + 1, HOP_MS))
    for capture in (args.original, args.candidate):
        rows = captured_windows(capture.read_text(encoding="utf-8-sig"))
        if [int(row[1]) for row in rows] != expected:
            raise ValueError(f"{capture.name} differs from the 250 ms scoring times")
        runs.append([int(row[1]) for row in rows if row[5] == "1"])
    before, after = (list(match_targets(manifest, events)) for events in runs)
    added = lost = 0
    with args.events.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["recording", "start_ms", "end_ms", "pattern", "background", "original_ms", "candidate_ms"])
        for (clip, old), (_, new) in zip(before, after, strict=True):
            writer.writerow([clip["file"], clip["start_ms"], clip.get("end_ms"), clip.get("pattern"),
                             clip.get("background"), old, new])
            added += old is None and new is not None
            lost += old is not None and new is None
    report = {"added_targets": added, "lost_targets": lost}
    for name, events, matches in zip(("original", "candidate"), runs, (before, after), strict=True):
        paired = {stamp for _, stamp in matches if stamp is not None}
        report[name] = score_triggers(manifest, events)
        report[name]["unmatched_ms"] = [stamp for stamp in events if stamp not in paired]
        result = report[name]
        mixed = [group for key, group in result["target_groups"].items() if key.startswith("mixed/")]
        mixed_line = f", mixed {sum(g['hits'] for g in mixed)}/{sum(g['targets'] for g in mixed)}" if mixed else ""
        print(f"{name}: {result['target_hits']}/{result['target_clips']}, {result['negative_triggers']} negative, "
              f"{result['mixed_unmatched_triggers']} additional triggers, median "
              f"{result['median_detection_from_clip_start_ms']} ms{mixed_line}")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{added} new detections, {lost} previously detected events missed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    tune = commands.add_parser("select")
    tune.add_argument("--wav", type=Path, required=True)
    tune.add_argument("--manifest", type=Path, required=True)
    tune.add_argument("--published", type=Path, required=True)
    tune.add_argument("--candidates", type=Path, nargs="+", required=True)
    tune.add_argument("--false-budget", type=int, default=6)
    tune.add_argument("--mixed-budget", type=int, default=0)
    tune.add_argument("--output", type=Path, required=True)
    checked = commands.add_parser("compare")
    checked.add_argument("--manifest", type=Path, required=True)
    checked.add_argument("--original", type=Path, required=True)
    checked.add_argument("--candidate", type=Path, required=True)
    checked.add_argument("--events", type=Path, required=True)
    checked.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (select if args.action == "select" else compare)(args)


if __name__ == "__main__":
    main()
