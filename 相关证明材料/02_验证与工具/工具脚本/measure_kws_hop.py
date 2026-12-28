"""Replay the same PCM and frozen suffix model at two window steps."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from contextlib import closing
import csv
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from train_kws_acoustic import SHORT_MS, groups, mixed_hits, recordings
from kws_data import SAMPLE_RATE, StreamingLogMel
from kws_conversation import score_recording
from kws_model import forward_int8
from kws_stream import KeywordTrigger, pcm_windows
from kws_stream_eval import score_triggers
from kws_suffix import StreamingSuffix, apply_suffix
from train_kws import load_quant_bundle


def replay(wav, hop_ms, profile, weights, *, fixed_history=False):
    hop_samples = hop_ms * SAMPLE_RATE // 1000
    logmel = StreamingLogMel(hop_samples, profile.get("noise_reduction", False),
                             standard_mel=profile.get("standard_mel", False))
    suffix = StreamingSuffix(hop_samples, profile["suffix_layout"])
    rule = profile["trigger"]
    history_step = profile.get("hop_ms", hop_ms) if fixed_history else hop_ms
    if history_step % hop_ms:
        raise ValueError("The new step must divide the existing trigger history step")
    phase_count = history_step // hop_ms
    triggers = [KeywordTrigger(**rule) for _ in range(phase_count)]
    next_allowed_ms = 0
    ends, events = [], []
    started = perf_counter()
    with closing(pcm_windows(wav, hop_ms, profile.get("input_ms", 1000))) as source:
        while batch := list(islice(source, 128)):
            features = np.stack([logmel.features(end, pcm) for end, pcm in batch])
            tails = np.concatenate([suffix.batch_features(batch[start:start+suffix.wav_batch_size])
                                    for start in range(0, len(batch), suffix.wav_batch_size)])
            logits, _ = forward_int8(features, weights, want_layers=False)
            scores = apply_suffix(logits, tails, weights["suffix"])
            for (end, _), score in zip(batch, scores, strict=True):
                end_ms = end * 1000 // SAMPLE_RATE
                phase = len(ends) % phase_count
                ends.append(end_ms)
                fired = triggers[phase].update(score.tolist())
                if fired and end_ms >= next_allowed_ms:
                    events.append(end_ms)
                    next_allowed_ms = end_ms + rule.get("holdoff_windows", 0) * history_step
    return np.asarray(ends), events, dict(windows=len(ends), main_fft=logmel.fft_frames,
                                         suffix_fft=suffix.fft_frames, seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("ami", "icsi", "meeting-plan", "bundle", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--audio", type=Path, nargs="+", required=True)
    parser.add_argument("--command-test", type=Path, nargs="+", default=[])
    parser.add_argument("--hop-ms", type=int, nargs="+", default=(250, 240))
    parser.add_argument("--fixed-history", action="store_true",
                        help="give each offset its original trigger history and share the holdoff")
    parser.set_defaults(command_train=[], command_dev=[])
    args = parser.parse_args()
    weights, _, _ = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    sources = list(recordings(args, "test", groups(args)))
    results = []
    for row, wav, name in sources:
        for hop_ms in args.hop_ms:
            ends, events, work = replay(wav, hop_ms, profile, weights, fixed_history=args.fixed_history)
            if "targets" in row:
                scored = score_recording(row, ends, events)
                short = [word for word in scored["words"] if word["end_ms"] - word["start_ms"] <= SHORT_MS]
                summary = dict(room=row["room"], targets=scored["targets"], hits=scored["hits"],
                               short_targets=len(short), short_hits=sum(word["trigger_ms"] is not None for word in short),
                               false_triggers=scored["false_triggers"])
            else:
                scored = score_triggers(row, events)
                summary = dict(room="commands", targets=scored["target_clips"], hits=scored["target_hits"],
                               mixed_hits=mixed_hits(scored), false_triggers=scored["negative_triggers"],
                               extra_triggers=scored["mixed_unmatched_triggers"])
            result = dict(recording=name, hop_ms=hop_ms, **summary, **work)
            results.append(result)
            print(result, flush=True)
    columns = dict.fromkeys(key for result in results for key in result)
    with (args.out / "hop_comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, columns)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
