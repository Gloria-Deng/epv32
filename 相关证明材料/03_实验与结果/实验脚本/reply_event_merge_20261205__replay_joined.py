"""Apply the word-aware merge to any WAV or to its official PYNQ replay."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from merge_reply_events import HERE, merge
from endpoint_features import ROOT
from endpoint_int8 import margin, propose_events
from kws_data import TARGET_CLASS
from kws_stream_eval import captured_windows
from stream_features import command_stream, endpoint_stream
from train_kws import load_quant_bundle
from kws_stream import KeywordTrigger


def official_events(capture, times):
    rows = captured_windows(capture.read_text(encoding="utf-8-sig"))
    if not np.array_equal([int(row[1]) for row in rows], times):
        raise ValueError("Capture window times do not cover the input recording")
    return np.array([int(row[1]) for row in rows if row[5] == "1"], dtype=np.int64)


def replay(wav, core, profile, choice, weights, capture=None):
    times, scores, energy = endpoint_stream(wav, lambda features: margin(features, weights))
    coarse = times[times % 250 == 0]
    peaks, strengths, _ = propose_events(times, scores, ())
    proposals = peaks[strengths >= choice["add_at"]]
    grid = coarse[:0] if capture else coarse
    raw = command_stream(wav, grid, proposals, core)
    requests = np.union1d(grid, proposals)
    if capture:
        original = official_events(capture, coarse)
    elif coarse.size:
        logits = raw[np.searchsorted(requests, coarse)]
        trigger = KeywordTrigger(**profile["trigger"])
        original = np.asarray([time for time, row in zip(coarse, logits, strict=True)
                               if trigger.update(row.tolist())], dtype=np.int64)
    else:
        original = coarse
    _, _, support = propose_events(times, scores, original)
    if proposals.size:
        proposed_logits = raw[np.searchsorted(requests, proposals)].astype(np.int16)
        agreement = proposed_logits[:, TARGET_CLASS] - np.delete(proposed_logits, TARGET_CLASS, axis=1).max(axis=1)
        proposals = proposals[agreement >= choice["agree_at"]]
    merged, decisions = merge(original[support >= choice["keep_at"]], proposals, energy)
    return original, merged, decisions


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--board-windows", type=Path)
    args = parser.parse_args()
    bundle = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    core, _, _ = load_quant_bundle(bundle)
    profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    endpoint = HERE.parent / "reply_endpoints_20261205"
    choice = json.loads((endpoint / "selected.json").read_text(encoding="utf-8"))
    with np.load(endpoint / "endpoint_weights.npz") as weights:
        original, corrected, decisions = replay(args.wav, core, profile, choice, weights, args.board_windows)
    values = dict(recording=args.wav.name, original_device="PYNQ" if args.board_windows else "computer",
                  original_ms=original.tolist(), merged_ms=corrected.tolist(),
                  suppressed=[dict(proposal_ms=a, companion_ms=b, reason=reason) for a, b, reason in decisions])
    args.out.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(args.wav.name, len(original), len(corrected))


if __name__ == "__main__":
    main()
