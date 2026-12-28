"""Compare the available acoustic support when shifting a word's scoring window."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from fit_sampling import ROOT
from kws_data import SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, feature_crops, groups, integer_logits
from train_kws_phases import current_score


def scores_at(pcm, ends, weights, profile, layout):
    spacing = profile["hop_ms"]
    histories = ends[:, None] - spacing * np.arange(2, -1, -1)
    times, mapping = np.unique(histories, return_inverse=True)
    features = feature_crops(pcm, times * (SAMPLE_RATE // 1000), layout)
    all_scores = integer_logits(features, weights)
    history_scores = all_scores[mapping.flatten()]
    return history_scores[2::3].astype(np.int16), current_score(history_scores, profile)[2::3]


def opportunities(pcm, meeting, words, model, layout, weights, profile):
    for i, word in enumerate(words):
        begin, end = word["start_ms"], word["end_ms"]
        if end - begin > SHORT_MS:
            continue
        first = max(1500, begin + 100)
        last = min(end + 500, len(pcm) * 1000 // SAMPLE_RATE)
        if i + 1 < len(words):
            last = min(last, words[i + 1]["start_ms"] + 99)
        if last < first:
            continue
        ends = np.arange((first + 24) // 25 * 25, last + 1, 25)
        if not ends.size:
            continue
        raw, score = scores_at(pcm, ends, weights, profile, layout)
        margin = raw[:, TARGET_CLASS] - np.delete(raw, TARGET_CLASS, axis=1).max(axis=1)
        normal = ends % 250 == 0
        low = profile["trigger"]["weak_margin"]
        yield dict(model=model, meeting=meeting, speaker=word["speaker"], begin_ms=begin, end_ms=end,
                   duration_ms=end-begin, overlap=int(word["overlaps"]),
                   coarse_windows=int(normal.sum()), fine_windows=len(ends),
                   coarse_yes_first=int((margin[normal] > 0).any()), fine_yes_first=int((margin > 0).any()),
                   coarse_above_weak=int((score[normal] >= low).any()), fine_above_weak=int((score >= low).any()),
                   coarse_peak=int(score[normal].max()) if normal.any() else "",
                   fine_peak=int(score.max()), fine_peak_ms=int(ends[score.argmax()]))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ami", "plan", "audio", "uniform", "dense", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    official = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    models = []
    for name, folder, layout in (("official", official, "original"), ("uniform", args.uniform, "original"),
                                 ("dense", args.dense, "short-reply")):
        weights, _, _ = load_quant_bundle(folder)
        profile = json.loads((folder / "trigger_profile.json").read_text(encoding="utf-8"))
        models.append((name, layout, weights, profile))
    meetings = groups(SimpleNamespace(ami=args.ami, icsi=None, meeting_plan=args.plan))["test"]
    rows = []
    for meeting in meetings:
        name = meeting["meeting"]
        wav = args.audio / f"{name}.Array1-01.wav"
        pcm = read_wav_pcm16(wav)
        for model in models:
            rows.extend(opportunities(pcm, name, meeting["targets"], *model))
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
