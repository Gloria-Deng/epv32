"""Replay the fixed endpoint model with a second acoustic merge rule."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import csv
import json

import numpy as np

from merge_reply_events import HERE, merge
from endpoint_features import ROOT, load_powers, receptive_fields
from endpoint_int8 import margin
from evaluate_endpoints import agreement_at, event_scores, grade, load_reference
from kws_stream_eval import match_targets
from train_kws import load_quant_bundle


def recording(args, directory, model, profile, weights, selection):
    name = directory.name
    wav = directory / "continuous.wav"
    truth = json.loads((directory / "continuous_manifest.json").read_text(encoding="utf-8"))
    power = load_powers(wav, args.cache)
    times = np.arange(1000, (len(power)-1)*10+1, 50)
    features = receptive_fields(power, times)
    coarse, original = load_reference(wav, name, args, model, profile)
    peaks, strength, support, prior = event_scores((name, truth, times, features, coarse, original), margin(features, weights))
    selected = strength >= selection["add_at"]
    agreement = agreement_at(args, name, wav, peaks[selected], model)
    proposals = peaks[selected][agreement >= selection["agree_at"]]
    kept = original[support >= selection["keep_at"]]
    return name, truth, power, coarse, original, kept, proposals, prior


def remove_duplicates(prior, candidates):
    """The previous selection joined nearby timestamps with a fixed time interval."""
    kept = []
    for t in candidates:
        i = np.searchsorted(prior, t - 1000)
        if i < len(prior) and prior[i] <= t + 250:
            continue
        if not kept or t - kept[-1] >= 1250:
            kept.append(t)
    return np.sort(np.r_[prior, np.asarray(kept, dtype=np.int64)])


def scored_rows(name, truth, coarse, versions):
    for version, detected in versions.items():
        row = grade(truth, coarse, detected)
        row.pop("matched")
        yield dict(recording=name, version=version, **row, events=len(detected))


def compare(args):
    bundle = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    model, _, _ = load_quant_bundle(bundle)
    profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    preset = HERE.parent / "reply_endpoints_20261205"
    selection = json.loads((preset / "selected.json").read_text(encoding="utf-8"))
    counts, removed, additions = [], [], []
    with np.load(preset / "endpoint_weights.npz") as weights:
        for folder in args.recordings:
            name, truth, power, coarse, original, kept, proposals, _ = recording(args, folder, model, profile, weights, selection)
            before = remove_duplicates(kept, proposals)
            after, decisions = merge(kept, proposals, power)
            counts.extend(scored_rows(name, truth, coarse, {"official": original, "time_join": before, "acoustic_join": after}))
            removed.extend(dict(recording=name, proposal=t, competing_event=other, decision=why)
                           for t, other, why in decisions if t in before and t not in after)
            for style, triggers in (("time_join", before), ("acoustic_join", after)):
                matched = {time: clip for clip, time in match_targets(truth, triggers) if time is not None}
                for time in sorted(set(triggers)-set(original)):
                    clip = matched.get(time)
                    additions.append(dict(recording=name, version=style, trigger_ms=int(time),
                                          negative=int(truth["negative_start_ms"] <= time <= truth["negative_ms"]),
                                          annotated=clip["file"] if clip else "",
                                          start_ms=clip["start_ms"] if clip else "",
                                          end_ms=clip["end_ms"] if clip else "",
                                          background=clip["background"] if clip else ""))
    for path, rows in (("command_score.csv", counts), ("changed_events.csv", removed), ("new_triggers.csv", additions)):
        if rows:
            with (args.out / path).open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    for row in counts:
        print(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    compare(args)
