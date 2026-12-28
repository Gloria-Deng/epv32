"""Replay a WAV with the original trigger and optional word-ending confirmation."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from endpoint_features import ROOT, powers, receptive_fields
from endpoint_int8 import margin
from kws_data import read_wav_pcm16
from train_kws import load_quant_bundle
from train_kws_acoustic import feature_crops, integer_logits
from train_kws_phases import current_score
from train_kws_trigger import events_at


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    original, _, _ = load_quant_bundle(folder)
    profile = json.loads((folder / "trigger_profile.json").read_text(encoding="utf-8"))
    tuning = json.loads(args.selection.read_text(encoding="utf-8"))
    pcm = read_wav_pcm16(args.wav)
    stops = np.arange(16000, len(pcm) + 1, 4000)
    official, confirmed = [], []
    if len(stops):
        raw = integer_logits(feature_crops(pcm, stops, "original"), original)
        coarse = stops // 16
        main_scores = current_score(raw, profile)
        official = events_at(coarse.tolist(), main_scores, profile["trigger"])
        if official:
            table = powers(pcm)
            times = np.arange(1000, (len(table) - 1) * 10 + 1, 50)
            events = np.asarray(official, dtype=np.int64)
            spans = [(times >= time - 350) & (times <= time + 100) for time in events]
            relevant = np.any(np.asarray(spans), axis=0)
            with np.load(args.weights) as weights:
                scores = margin(receptive_fields(table, times[relevant]), weights)
            support = np.array([scores[span[relevant]].max(initial=-2**31) for span in spans])
            strong = main_scores[np.searchsorted(coarse, events)] >= profile["trigger"]["strong_margin"]
            confirmed = events[(support >= tuning["keep_at"]) | strong].tolist()
    result = dict(recording=args.wav.name, official_ms=official, confirmed_ms=confirmed,
                  removed=len(official)-len(confirmed))
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.wav.name, len(official), len(confirmed))


if __name__ == "__main__":
    main()
