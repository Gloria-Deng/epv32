"""Prepare and score a reproducible continuous replay of public Speech Commands audio."""

import argparse
import json
from pathlib import Path
import re
import sys
import wave

import numpy as np

from kws_data import CLASSES, SAMPLE_RATE, TARGET_CLASS, collect_split, read_wav_pcm16

SEED = 20261202
GAP_SAMPLES = SAMPLE_RATE // 2
SEGMENT_MS = 1500
HOP_MS = 250
WINDOW_RESULT = re.compile(
    r"^KWS_WINDOW step=(\d+) end_ms=(\d+) cycles=(\d+) host_ms=([\d.]+) "
    r"predicted=(\w+) trigger=([01]) scores=([\d -]+)$", re.M
)


def prepare(test_root, out):
    out.mkdir(parents=True, exist_ok=True)
    grouped = [[] for _ in CLASSES]
    for path, label in collect_split(test_root, "test", test_root):
        grouped[label].append(path)
    order = np.random.default_rng(SEED)
    for clips in grouped:
        order.shuffle(clips)
    limits = {"unknown": len(grouped[CLASSES.index("unknown")]), "silence": 64}
    negatives = [clip for label, clips in enumerate(grouped) if label != TARGET_CLASS
                 for clip in clips[:limits.get(CLASSES[label], 24)]]
    order.shuffle(negatives)
    targets = grouped[TARGET_CLASS][:64]
    negative_set = set(negatives)
    fillers = [clip for label, clips in enumerate(grouped) if label != TARGET_CLASS
               for clip in clips if clip not in negative_set]
    order.shuffle(fillers)

    clips = negatives + [clip for pair in zip(targets, fillers) for clip in pair]
    indices = {clip: label for label, group in enumerate(grouped) for clip in group}
    manifest = {"seed": SEED, "sample_rate": SAMPLE_RATE, "window_ms": 1000, "hop_ms": HOP_MS,
                "negative_ms": 1000 + len(negatives) * SEGMENT_MS,
                "audio_ms": 1000 + len(clips) * SEGMENT_MS, "clips": []}
    with wave.open(str(out / "continuous.wav"), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(np.zeros(SAMPLE_RATE, dtype="<i2").tobytes())
        silence = np.zeros(GAP_SAMPLES, dtype="<i2").tobytes()
        for index, clip in enumerate(clips):
            pcm = read_wav_pcm16(clip)[:SAMPLE_RATE]
            padded = np.zeros(SAMPLE_RATE, dtype="<i2")
            padded[:len(pcm)] = (pcm * 32768).round().clip(-32768, 32767).astype("<i2")
            audio.writeframes(padded.tobytes() + silence)
            manifest["clips"].append({"file": clip.relative_to(test_root).as_posix(), "class": CLASSES[indices[clip]],
                                      "start_ms": 1000 + index * SEGMENT_MS})
    (out / "continuous_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(negatives)} negative clips, {len(targets)} target clips, {manifest['audio_ms'] / 1000:g} s")


def summarize(manifest_path, capture):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    transcript = capture.read_text(encoding="utf-8-sig")
    hop_line = re.search(r"^KWS_HOP_MS=(\d+)$", transcript, re.M)
    hop_ms = int(hop_line[1]) if hop_line else manifest["hop_ms"]
    rows = WINDOW_RESULT.findall(transcript)
    end_times = list(range(manifest["window_ms"], manifest["audio_ms"] + 1, hop_ms))
    if "EPV32_PYNQ_OK" not in transcript or end_times != [int(row[1]) for row in rows]:
        raise ValueError("Board capture does not cover the complete replay")
    triggers = [int(row[1]) for row in rows if row[5] == "1"]
    host_ms = np.asarray([float(row[3]) for row in rows])
    return {
        "audio_seconds": manifest["audio_ms"] / 1000,
        "negative_seconds": manifest["negative_ms"] / 1000,
        "windows": len(rows), "hop_ms": hop_ms, **score_triggers(manifest, triggers),
        "median_epv_cycles": float(np.median([int(row[2]) for row in rows])),
        "median_host_window_ms": float(np.median(host_ms)),
        "p95_host_window_ms": float(np.percentile(host_ms, 95)),
    }


def score_triggers(manifest, triggers):
    false_on_negative = sum(t <= manifest["negative_ms"] for t in triggers)
    target_starts = [x["start_ms"] for x in manifest["clips"] if x["class"] == CLASSES[TARGET_CLASS]]
    matched = [next((t for t in triggers if start + HOP_MS <= t <= start + SEGMENT_MS), None)
               for start in target_starts]
    detections = [t - start for start, t in zip(target_starts, matched) if t is not None]
    return {
        "target_clips": len(target_starts), "target_hits": len(detections),
        "negative_triggers": false_on_negative,
        "negative_triggers_per_hour": 3_600_000 * false_on_negative / manifest["negative_ms"],
        "mixed_unmatched_triggers": len(triggers) - false_on_negative - len(detections),
        "median_detection_from_clip_start_ms": float(np.median(detections)) if detections else None,
    }


def tune_validation(bundle, wav_path, manifest_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flow/pynq_z2"))
    from kws_model import forward_int8
    from kws_data import features_from_pcm
    from kws_stream import KeywordTrigger, pcm_windows
    from train_kws import load_quant_bundle

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    quantized, _, _ = load_quant_bundle(bundle)
    ends, features = zip(*((end * 1000 // SAMPLE_RATE, features_from_pcm(pcm))
                           for end, pcm in pcm_windows(wav_path, HOP_MS // 2)))
    x = np.stack(features)
    scores = np.concatenate([forward_int8(x[i:i + 128], quantized)[0] for i in range(0, len(x), 128)]).tolist()

    def evaluate(hop, confirm, weak, strong):
        settings = {"weak_margin": weak, "strong_margin": strong, "confirm_windows": confirm,
                    "rearm_windows": 500 // hop}
        trigger = KeywordTrigger(**settings)
        stride = hop // (HOP_MS // 2)
        events = [end for end, output in zip(ends[::stride], scores[::stride]) if trigger.update(output)]
        return {"hop_ms": hop, "trigger": settings, **score_triggers(manifest, events)}

    baseline = evaluate(HOP_MS, 2, None, None)
    candidates = [baseline]
    for hop, confirmations in ((250, (2,)), (125, (2, 3, 4))):
        for confirm in confirmations:
            for weak in (None, -2, 0, 2):
                candidates.extend(evaluate(hop, confirm, weak, strong) for strong in (None, 3, 5, 7, 9, 12))
    eligible = [c for c in candidates if c["negative_triggers"] <= baseline["negative_triggers"]
                and c["mixed_unmatched_triggers"] <= baseline["mixed_unmatched_triggers"]]
    selected = max(eligible, key=lambda c: (c["target_hits"], -c["negative_triggers"],
                                           -c["mixed_unmatched_triggers"]))
    return {"hop_ms": selected["hop_ms"], "trigger": selected["trigger"], "validation_windows": len(ends),
            "validation_negative_seconds": manifest["negative_ms"] / 1000,
            "baseline": baseline, "selected": selected, "candidates": candidates}


def compare_captures(bundle, wav_path, captures):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flow/pynq_z2"))
    from kws_data import features_from_pcm
    from kws_model import forward_int8
    from kws_stream import pcm_windows
    from train_kws import load_quant_bundle

    runs = []
    for capture in captures:
        text = capture.read_text(encoding="utf-8-sig")
        if "EPV32_PYNQ_OK" not in text:
            raise ValueError(f"Board capture did not complete: {capture}")
        runs.append([(int(end), prediction, int(trigger), scores)
                     for _, end, _, _, prediction, trigger, scores in WINDOW_RESULT.findall(text)])
    first, *others = runs
    if not first or any(run != first for run in others):
        raise ValueError("Board captures disagree on window times, scores or triggers")

    hop = first[1][0] - first[0][0] if len(first) > 1 else HOP_MS
    pcm = list(pcm_windows(wav_path, hop))
    if [end * 1000 // SAMPLE_RATE for end, _ in pcm] != [time for time, *_ in first]:
        raise ValueError("Board capture and WAV playback use different windows")
    quantized, _, _ = load_quant_bundle(bundle)
    for start in range(0, len(pcm), 128):
        frames = np.stack([features_from_pcm(samples) for _, samples in pcm[start:start + 128]])
        expected, _ = forward_int8(frames, quantized)
        reported = [[int(score) for score in row[3].split()] for row in first[start:start + len(frames)]]
        if not np.array_equal(expected, reported):
            raise ValueError(f"Python and board scores differ in the batch starting at window {start}")
    return {"captures": len(runs), "windows": len(first), "python_scores_compared": len(first) * len(CLASSES)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("--test-root", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--capture", type=Path, required=True)
    score.add_argument("--out", type=Path)
    tune = commands.add_parser("tune")
    tune.add_argument("--bundle", type=Path, required=True)
    tune.add_argument("--wav", type=Path, required=True)
    tune.add_argument("--manifest", type=Path, required=True)
    tune.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--bundle", type=Path, required=True)
    compare.add_argument("--wav", type=Path, required=True)
    compare.add_argument("--captures", type=Path, nargs="+", required=True)
    compare.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.test_root, args.out)
    else:
        if args.action == "tune":
            result = tune_validation(args.bundle, args.wav, args.manifest)
        elif args.action == "compare":
            result = compare_captures(args.bundle, args.wav, args.captures)
        else:
            result = summarize(args.manifest, args.capture)
        report = json.dumps(result, indent=2)
        if args.out:
            args.out.write_text(report + "\n", encoding="utf-8")
        print(json.dumps(result["selected"], indent=2) if args.action == "tune" else report)


if __name__ == "__main__":
    main()
