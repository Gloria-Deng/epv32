"""Locate the strongest spectral response around annotated short replies."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from kws_data import CLIP_SAMPLES, FRAME_LEN, SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_suffix import FRICATION_FAST, band_levels, describe, load_suffix, positions
from kws_stream_eval import captured_windows
from train_kws_acoustic import SHORT_MS
from train_kws_frication import align_ending
from train_kws_phases import current_score
from train_kws_temporal import words_for
from kws_conversation import meeting_index
from zipfile import ZipFile


def phase_levels(windows):
    offsets = positions(FRICATION_FAST)
    frames = np.lib.stride_tricks.sliding_window_view(windows, FRAME_LEN, axis=1)[:, offsets]
    return band_levels(frames.reshape(-1, FRAME_LEN), FRICATION_FAST).reshape(*frames.shape[:-1], 4)


def spectral_scores(levels, model):
    desc = describe(levels, FRICATION_FAST)
    scores = (desc.astype(np.int32) @ model["weights"].T + model["bias"]).min(axis=-1)
    return scores >> model["shift"]


def damp_high_bands(levels, centres, begin_ms, end_ms):
    modified = levels.copy()
    target = (centres >= begin_ms) & (centres < end_ms)
    modified[..., 2:][target] -= 12
    return modified, int(target.sum())


def inspect_word(pcm, bounds, raw, event, word, following_start, model):
    first, last = word["start_ms"], word["end_ms"]
    eligible = (bounds >= first + 100) & (bounds <= min(last + 500, following_start + 99))
    ends = bounds[eligible]
    if not len(ends):
        return None
    start = (ends - 1000) * SAMPLE_RATE // 1000
    windows = np.lib.stride_tricks.sliding_window_view(pcm, CLIP_SAMPLES)[start]
    match, _, _ = align_ending(ends, [word], FRICATION_FAST)
    levels = phase_levels(windows)
    original = spectral_scores(levels, model)
    peak, phase = np.unravel_index(original.argmax(), original.shape)
    scores = raw[eligible]
    main_margin = scores[:, TARGET_CLASS] - np.delete(scores, TARGET_CLASS, axis=-1).max(axis=-1)
    result = {
        "start_ms": first,
        "end_ms": last,
        "short_ms": last-first,
        "joined": int(word["joined"]),
        "overlaps": int(word["overlaps"]),
        "nominal_matching_phases": int(match.sum()),
        "peak_has_word_alignment": int(match[peak, phase]),
        "peak_window_end_ms": int(ends[peak]),
        "max_yes_margin": int(main_margin.max()),
        "max_original_trigger_score": int(event[eligible].max()),
        "max_suffix_response": int(original[peak, phase]),
    }
    if match.any():
        offsets_ms = (positions(FRICATION_FAST) + FRAME_LEN / 2) * 1000 / SAMPLE_RATE - 1000
        centres = ends[:, None, None] + offsets_ms
        cut = min(85, (last - first) // 2)
        weak_tail, tail_frames = damp_high_bands(levels, centres, last-cut, last)
        weak_early, early_frames = damp_high_bands(levels, centres, last-2*cut, last-cut)
        result["aligned_suffix_response"] = int(original[match].max())
        result["tail_high_bands_lowered"] = int(spectral_scores(weak_tail, model)[match].max())
        result["earlier_high_bands_lowered"] = int(spectral_scores(weak_early, model)[match].max())
        result["tail_frames_edited"] = tail_frames
        result["earlier_frames_edited"] = early_frames
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--annotations", type=Path, required=True)
    args.add_argument("--capture-dir", type=Path, required=True)
    args.add_argument("--bundle", type=Path, required=True)
    args.add_argument("--audio", type=Path, nargs="+", required=True)
    args.add_argument("--out", type=Path, required=True)
    opt = args.parse_args()
    model = load_suffix(opt.bundle)
    profile = json.loads((opt.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    result = []
    with ZipFile(opt.annotations) as notes:
        index = meeting_index(notes)
        for sequence, wav in enumerate(opt.audio, 1):
            meeting, _ = wav.stem.split(".")
            words, _ = words_for(notes, index, meeting)
            path = opt.capture_dir / f"reference_meeting_windows_{sequence}.txt"
            windows = captured_windows(path.read_text(encoding="utf-8-sig"))
            ends = np.array([int(row[1]) for row in windows])
            raw = np.array([row[6].split() for row in windows], dtype=np.int16)
            pcm = read_wav_pcm16(wav)
            event = current_score(raw, profile)
            following = [w["start_ms"] for w in words[1:]] + [int(ends[-1])]
            for word, next_at in zip(words, following, strict=True):
                if word["end_ms"] - word["start_ms"] > SHORT_MS:
                    continue
                values = inspect_word(pcm, ends, raw, event, word, next_at, model)
                if values:
                    result.append({"meeting": meeting, "speaker": word["speaker"], **values})
    with opt.out.open("w", newline="", encoding="utf-8-sig") as stream:
        columns = list(dict.fromkeys(key for row in result for key in row))
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        table.writerows(result)
    aligned = [row for row in result if row["nominal_matching_phases"]]
    print(len(result), "short words;", len(aligned), "with nominal support;",
          sum(row["peak_has_word_alignment"] for row in result), "peaks in support")
    print(sum(row["max_yes_margin"] > 0 for row in result), "strict top-class short words")
    scores = [row["max_original_trigger_score"] for row in result]
    print("Original trigger peak", min(scores), max(scores))
    print("At or above weak trigger:", sum(score >= profile["trigger"]["weak_margin"] for score in scores))
    for key in ("tail_high_bands_lowered", "earlier_high_bands_lowered"):
        print(key, [row["aligned_suffix_response"] - row[key] for row in aligned])


if __name__ == "__main__":
    main()

