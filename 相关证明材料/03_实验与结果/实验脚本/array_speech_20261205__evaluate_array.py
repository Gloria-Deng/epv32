"""Compare frozen keyword inference on full single-microphone and array recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import islice
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from array_frontend import VIEWS
from download_ami_array import filename
from kws_conversation import meeting_index, score_recording
from kws_data import CLASSES, SAMPLE_RATE, TARGET_CLASS, StreamingLogMel
from kws_model import forward_int8
from kws_stream import pcm_windows
from train_kws import load_quant_bundle
from train_kws_phases import current_score
from train_kws_temporal import words_for
from train_kws_trigger import events_at

SHORT_MS = 275
MODES = ("mono", *VIEWS)
ROOM = {"IB": "Idiap", "IS": "Idiap", "EN": "Edinburgh", "ES": "Edinburgh", "TS": "TNO"}


def subject_recordings(groups, split, ami):
    with ZipFile(ami) as archive:
        entries = meeting_index(archive)
        result = []
        for name in groups[split]:
            targets, _ = words_for(archive, entries, name)
            for word in targets:
                word.pop("short")
            result.append(dict(meeting=name, room=ROOM[name[:2]], targets=targets))
        return result


def measure(task):
    output, bundle, wav, name = task
    dest = output / f"{name}.npz"
    if dest.is_file():
        return
    weights, _, _ = load_quant_bundle(bundle)
    profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    hop_ms = profile["hop_ms"]
    features = StreamingLogMel(
        SAMPLE_RATE * hop_ms // 1000, profile.get("noise_reduction", False),
        standard_mel=profile.get("standard_mel", False),
    )
    windows = pcm_windows(wav, hop_ms, profile["input_ms"])
    scores, ends = [], []
    while batch := list(islice(windows, 128)):
        x = np.stack([features.features(end, pcm) for end, pcm in batch])
        result, _ = forward_int8(x, weights, want_layers=False)
        scores.append(result)
        ends.extend(end * 1000 // SAMPLE_RATE for end, _ in batch)
    np.savez_compressed(dest, ends=np.asarray(ends), scores=np.concatenate(scores))
    print(name, len(ends), flush=True)


def source_wav(paths, rendered, meeting, mode):
    if mode == "mono":
        return Path(paths[filename(meeting, 1)])
    return rendered / f"{meeting}.{mode}.wav"


def read_scores(path):
    with np.load(path) as arrays:
        return arrays["ends"], arrays["scores"]


def analyze(row, scores, ends, profile, mode):
    margins = current_score(scores, profile)
    events = events_at(ends, margins, profile["trigger"])
    measured = score_recording({**row, "microphone": mode}, ends, events)
    words = measured.pop("words")
    short = sum(word["end_ms"] - word["start_ms"] <= SHORT_MS for word in words)
    short_hits = 0
    detailed = []
    competitors = np.delete(scores, TARGET_CLASS, axis=1)
    lead = scores[:, TARGET_CLASS].astype(int) - competitors.max(axis=1)
    top = np.argmax(scores, axis=1)
    targets = row["targets"]
    following = {(word["speaker"], word["start_ms"], word["end_ms"]): next_word["start_ms"] + 99
                 for word, next_word in zip(targets, targets[1:])}
    for word in words:
        duration = word["end_ms"] - word["start_ms"]
        short_hits += (duration <= SHORT_MS and word["trigger_ms"] is not None)
        stop = word["end_ms"] + 500
        key = word["speaker"], word["start_ms"], word["end_ms"]
        nearby = (ends >= word["start_ms"] + 100) & (ends <= min(stop, following.get(key, stop)))
        peak = np.flatnonzero(nearby)
        strongest = int(peak[np.argmax(lead[peak])]) if len(peak) else None
        detailed.append(dict(meeting=row["meeting"], room=row["room"], mode=mode, **word,
                             duration_ms=duration,
                             best_window_ms=ends[strongest] if strongest is not None else None,
                             best_lead=int(lead[strongest]) if strongest is not None else None,
                             best_trigger_score=int(np.max(margins[nearby])) if len(peak) else None,
                             best_class=CLASSES[top[strongest]] if strongest is not None else "",
                             yes_top_windows=int(np.count_nonzero(top[nearby] == TARGET_CLASS))))
    measured.update(room=row["room"], short_targets=short, short_hits=short_hits,
                    false_per_hour=measured["false_triggers"] * 3600 / measured["negative_seconds"])
    return measured, detailed, events


def summaries(results):
    grouped = {}
    counters = ("targets", "hits", "short_targets", "short_hits", "false_triggers", "negative_seconds")
    for row in results:
        agg = grouped.setdefault((row["room"], row["microphone"]), dict.fromkeys(counters, 0))
        for name in counters:
            agg[name] += row[name]
    return [
        dict(room=room, mode=mode, **sums, false_per_hour=sums["false_triggers"] * 3600 / sums["negative_seconds"])
        for (room, mode), sums in sorted(grouped.items())
    ]


def choose(room_rows, modes):
    reference = {row["room"]: row for row in room_rows if row["mode"] == "mono"}
    options = []
    for mode in modes:
        if mode == "mono":
            continue
        rows = [row for row in room_rows if row["mode"] == mode]
        changes = [{name: row[name] - reference[row["room"]][name]
                    for name in ("hits", "short_hits", "false_triggers")} for row in rows]
        options.append(dict(
            mode=mode, higher_false_rooms=sum(row["false_triggers"] > 0 for row in changes),
            short_gain=sum(row["short_hits"] for row in changes), total_gain=sum(row["hits"] for row in changes),
            false_change=sum(row["false_triggers"] for row in changes),
        ))
    return sorted(options, key=lambda row: (row["higher_false_rooms"], -row["short_gain"],
                                           -row["total_gain"], row["false_change"], row["mode"]))


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ami", "groups", "paths", "rendered", "bundle", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    groups = json.loads(args.groups.read_text(encoding="utf-8"))
    paths = json.loads(args.paths.read_text(encoding="utf-8"))
    recordings = subject_recordings(groups, args.split, args.ami)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    work = []
    for row in recordings:
        for mode in args.modes:
            meeting = row["meeting"]
            wav = source_wav(paths, args.rendered, meeting, mode)
            work.append((args.cache, args.bundle, wav, f"{meeting}.{mode}"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure, work))
    records, words = [], []
    for row in recordings:
        for mode in args.modes:
            ends, scores = read_scores(args.cache / f"{row['meeting']}.{mode}.npz")
            measured, detailed, _ = analyze(row, scores, ends, profile, mode)
            records.append(measured)
            words.extend(detailed)
    by_room = summaries(records)
    write_table(args.out / "meetings.csv", records)
    write_table(args.out / "rooms.csv", by_room)
    write_table(args.out / "words.csv", words)
    if args.split == "development":
        options = choose(by_room, args.modes)
        write_table(args.out / "development_options.csv", options)
        print(options, flush=True)


if __name__ == "__main__":
    main()
