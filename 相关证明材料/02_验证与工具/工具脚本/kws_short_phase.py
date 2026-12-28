"""Check short-word timing on finer offsets with the original 250 ms history."""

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

import numpy as np

from kws_data import CLIP_SAMPLES, SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_stream_eval import captured_windows
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, feature_crops, integer_logits
from train_kws_phases import current_score


def analyze(record, wav, capture, weights, profile, step_ms):
    pcm = read_wav_pcm16(wav)
    sample_ms = SAMPLE_RATE // 1000
    hop = SAMPLE_RATE // 4
    fine = round(sample_ms * step_ms)
    if hop % fine:
        raise ValueError("The finer step must divide 250 ms")
    phases = hop // fine
    triggers = profile["trigger"]
    weak, strong = triggers["weak_margin"], triggers["strong_margin"]
    captured = {int(row[1]): tuple(map(int, row[6].split()))
                for row in captured_windows(capture.read_text(encoding="utf-8-sig"))}
    result = []
    for i, word in enumerate(record["words"]):
        begin, end = word["start_ms"], word["end_ms"]
        if end - begin > SHORT_MS:
            continue
        latest = min(end + 500, len(pcm) // sample_ms)
        if i + 1 < len(record["words"]):
            latest = min(latest, record["words"][i+1]["start_ms"] + 99)
        start = max(CLIP_SAMPLES, (begin + 100) * sample_ms)
        ends = np.arange(((start + fine - 1) // fine) * fine, latest * sample_ms + 1, fine)
        if not ends.size:
            continue
        history = np.maximum(CLIP_SAMPLES, ends[:, None] - np.arange(4, -1, -1) * hop)
        unique, indices = np.unique(history, return_inverse=True)
        scores = integer_logits(feature_crops(pcm, unique, "original"), weights)[indices.reshape(history.shape)]
        event = np.asarray([current_score(row, profile)[-3:] for row in scores])
        raw_end = scores[:, -1].astype(np.int16)
        rival = np.delete(raw_end, TARGET_CLASS, axis=-1).max(1)
        leading = raw_end[:, TARGET_CLASS] - rival
        on_grid = (ends - CLIP_SAMPLES) % hop == 0
        for index in np.flatnonzero(on_grid):
            if tuple(raw_end[index]) != captured[int(ends[index] // sample_ms)]:
                raise ValueError(f"Original phase disagrees with board for {wav.name}")
        above = event >= weak
        confirmed = above[:, -1] & above[:, -2]
        if triggers.get("confirmation_span") == 3:
            confirmed |= above[:, -1] & above[:, -3]
        eligible = (event[:, -1] >= strong) | confirmed
        best = event[:, -1].argmax()
        result.append(dict(room=record["room"], recording=wav.stem, speaker=word["speaker"],
                           start_ms=begin, end_ms=end, actual_trigger_ms=word["trigger_ms"],
                           ends_250ms=int(on_grid.sum()), ends_fine=len(ends),
                           yes_top_250ms=int(np.any((leading > 0) & on_grid)),
                           yes_top_fine=int(np.any(leading > 0)),
                           peak_score_250ms=int(event[on_grid, -1].max()) if on_grid.any() else "",
                           peak_score_fine=int(event[best, -1]), peak_time_fine_ms=round(ends[best]/sample_ms, 2),
                           candidate_250ms=int(np.any(eligible & on_grid)), candidate_fine=int(np.any(eligible)),
                           candidate_phases=len(set((ends[eligible] // fine) % phases))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recordings", nargs="+", type=Path, required=True)
    parser.add_argument("--step-ms", type=float, default=31.25)
    args = parser.parse_args()
    weights, _, _ = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    rows = []
    for i, wav in enumerate(args.recordings, 1):
        data = json.loads((args.previous / "reference_words" / (wav.stem + ".json")).read_text(encoding="utf-8"))
        rows.extend(analyze(data, wav, args.previous / f"reference_meeting_windows_{i}.txt",
                            weights, profile, args.step_ms))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in ("ends_250ms", "ends_fine", "yes_top_250ms", "yes_top_fine", "candidate_250ms", "candidate_fine"):
        print(key, sum(row[key] for row in rows))
    print("short words", len(rows), "board hits", sum(row["actual_trigger_ms"] is not None for row in rows))


if __name__ == "__main__":
    main()
