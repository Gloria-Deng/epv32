"""Summarize complete computer replays and verify the available PYNQ samples."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]
from kws_stream_eval import WINDOW_RESULT, captured_windows
from kws_conversation import score_recording
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, groups, integer_logits, mixed_hits
from train_kws_phases import current_score, spoken_words
from train_kws_trigger import events_at


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(work, out, models, annotations):
    data = json.loads((work / "models/independent.json").read_text(encoding="utf-8"))
    rooms, shorts, mixed = [], [], []
    for name, result in data.items():
        by_room = defaultdict(list)
        for row in result["meeting"]:
            by_room[row["room"]].append(row)
            for word in row["words"]:
                if word["end_ms"] - word["start_ms"] <= SHORT_MS:
                    shorts.append(dict(model=name, meeting=row["meeting"], **word))
        for room, records in sorted(by_room.items()):
            short = [word for row in records for word in row["words"]
                     if word["end_ms"] - word["start_ms"] <= SHORT_MS]
            rooms.append(dict(model=name, room=room, meetings=len(records),
                              targets=sum(row["targets"] for row in records), hits=sum(row["hits"] for row in records),
                              short_targets=len(short), short_hits=sum(word["trigger_ms"] is not None for word in short),
                              false_triggers=sum(row["false_triggers"] for row in records),
                              no_target_seconds=round(sum(row["negative_seconds"] for row in records), 3)))
        for row in result["command"]:
            mixed.append(dict(model=name, target_hits=row["target_hits"], targets=row["target_clips"],
                              mixed_hits=mixed_hits(row), false_triggers=row["negative_triggers"],
                              extra_triggers=row["mixed_unmatched_triggers"]))
    write(out / "integer_by_room.csv", rooms)
    write(out / "integer_by_short_word.csv", shorts)
    write(out / "integer_mixed.csv", mixed)

    plan = json.loads((work / "meeting_plan.json").read_text(encoding="utf-8"))
    recordings = [name + ".Array1-01" for name in plan["ami"]["test"]] + ["epv32_speech_events_test"]
    metadata = groups(SimpleNamespace(ami=annotations, icsi=None, meeting_plan=work / "meeting_plan.json"))["test"]
    transcripts = spoken_words(annotations, [row["meeting"] for row in metadata])
    false_events = []
    for label, bundle in models.items():
        weights, _, _ = load_quant_bundle(bundle)
        profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
        layout = profile.get("standard_mel", False) or "original"
        for row in metadata:
            meeting = row["meeting"]
            with np.load(work / "cache" / f"{meeting}.Array1-01.{layout}.npz") as cache:
                ends = cache["ends"]
                scores = current_score(integer_logits(cache["features"], weights), profile)
            events = events_at(ends.tolist(), scores, profile["trigger"])
            truth = score_recording({**row, "microphone": "Array1-01"}, ends, events)
            matched = {word["trigger_ms"] for word in truth["words"]}
            for event in events:
                if event in matched:
                    continue
                context = [(begin, end, word) for begin, end, word in transcripts[meeting]
                           if event - 650 < end and begin < event + 80]
                nearest = min(context, key=lambda word: abs(word[1] - event), default=None)
                false_events.append(dict(model=label, meeting=meeting, event_ms=event,
                                         score=int(scores[np.searchsorted(ends, event)]),
                                         nearest_word=nearest[2] if nearest else "",
                                         words_near_event=" ".join(row[2] for row in context)))
    write(out / "computer_false_context.csv", false_events)
    progress = []
    for label, bundle in models.items():
        weights, _, _ = load_quant_bundle(bundle)
        profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
        layout = profile.get("standard_mel", False) or "original"
        for index, recording in enumerate(recordings, 1):
            path = work / f"{label}_{index}.txt"
            if not path.is_file():
                continue
            result = path.read_text(encoding="utf-8-sig")
            finished = "EPV32_PYNQ_OK" in result
            windows = captured_windows(result) if finished else WINDOW_RESULT.findall(result)
            if not windows:
                continue
            with np.load(work / "cache" / f"{recording}.{layout}.npz") as cache:
                ends = cache["ends"][:len(windows)]
                total = len(cache["ends"])
                logits = integer_logits(cache["features"][:len(windows)], weights)
            times = [int(row[1]) for row in windows]
            triggers = [int(row[1]) for row in windows if row[5] == "1"]
            given = np.array([row[6].split() for row in windows], dtype=np.int8)
            expected = events_at(times, current_score(logits, profile), profile["trigger"])
            if not np.array_equal(ends, times) or not np.array_equal(logits, given) or triggers != expected:
                raise ValueError(f"{label} {recording}: PYNQ output differs from the CPU replay")
            progress.append(dict(model=label, recording=recording, verified_windows=len(windows),
                                 expected_windows=total, verified_scores=logits.size,
                                 verified_events=len(triggers), complete=int(finished and len(windows) == total)))
    if progress:
        write(out / "board_progress.csv", progress)
        for row in progress:
            print(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ami", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = {"official": ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"}
    for name, layout in (("uniform", "original"), ("dense", "short-reply")):
        models[name] = Path((args.work / (layout + "_selected.txt")).read_text(encoding="utf-8").strip())
    report(args.work, args.out, models, args.ami)
