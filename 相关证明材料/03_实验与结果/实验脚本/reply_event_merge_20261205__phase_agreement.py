"""Measure whether aligning the two classifiers recovers short replies on development audio."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import numpy as np

from merge_reply_events import HERE, merge
from endpoint_features import ROOT, load_powers, receptive_fields
from endpoint_int8 import margin
from evaluate_endpoints import agreement_at, candidate_quality, event_scores, grade, load_reference, recordings
from fit_endpoints import meetings
from train_kws import load_quant_bundle


OFFSETS = {
    "synchronous": (0,),
    "one_step": (-50, 0, 50),
    "two_steps": (-100, -50, 0, 50, 100),
}


def development(args, tracks, choice, model, weights, profile):
    for name, wav, truth in tracks:
        band = load_powers(wav, args.cache)
        times = np.arange(1000, (len(band) - 1) * 10 + 1, 50)
        coarse, events = load_reference(wav, name, args, model, profile)
        features = receptive_fields(band, times)
        ends, strength, support, official = event_scores((name, truth, times, features, coarse, events), margin(features, weights))
        kept = events[support >= choice["keep_at"]]
        proposed = ends[strength >= choice["add_at"]]
        matrix = np.clip(proposed[:, None] + np.asarray(OFFSETS["two_steps"]), 1000, times[-1])
        sampled, mapping = np.unique(matrix, return_inverse=True)
        scores = agreement_at(args, name, wav, sampled, model)[mapping].reshape(matrix.shape)
        yield truth, coarse, kept, proposed, band, scores, official


def grid(args):
    base = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    model, _, _ = load_quant_bundle(base)
    profile = json.loads((base / "trigger_profile.json").read_text(encoding="utf-8"))
    preset = HERE.parent / "reply_endpoints_20261205"
    choice = json.loads((preset / "selected.json").read_text(encoding="utf-8"))
    plan = json.loads((preset / "meeting_plan.json").read_text(encoding="utf-8"))
    metadata = meetings(args.ami, plan)
    source = recordings(args, metadata, "development")
    with np.load(preset / "endpoint_weights.npz") as weights:
        entries = list(development(args, source, choice, model, weights, profile))
    original = [row[6] for row in entries]
    results = []
    for label, offsets in OFFSETS.items():
        index = [OFFSETS["two_steps"].index(value) for value in offsets]
        for threshold in (3, 6, 9, 12, 15):
            outcomes = []
            for truth, coarse, kept, proposed, band, matrix, _ in entries:
                acoustic = matrix[:, index].max(axis=1)
                combined, _ = merge(kept, proposed[acoustic >= threshold], band)
                outcomes.append(grade(truth, coarse, combined))
            rank, rooms = candidate_quality(original, outcomes)
            row = dict(alignment=label, minimum_margin=threshold, passes=rank[0], short_change=rank[1],
                       hits_change=rank[2], false_change=-rank[3],
                       **{room + "_false": values[2] for room, values in rooms.items()})
            results.append(row)
            print(row)
    with args.out.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("ami", "cache", "out", "command-dev"):
        parser.add_argument("--" + name, required=True, type=Path, nargs="+" if name=="command-dev" else None)
    parser.add_argument("--audio", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    grid(args)
