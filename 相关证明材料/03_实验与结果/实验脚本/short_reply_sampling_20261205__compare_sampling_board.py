"""Summarize the matching integer replays from three rooms and fixed background audio."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "phone_order_20261205")]
from compare_board import replay, short_scores, write
from kws_conversation import score_recording
from kws_stream_eval import score_triggers
from train_kws_acoustic import ROOM, SHORT_MS, groups, mixed_hits


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("work", "out", "ami", "mixed", "plan"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = groups(SimpleNamespace(ami=args.ami, icsi=None, meeting_plan=args.plan))
    mixed = json.loads((args.mixed / "continuous_manifest.json").read_text(encoding="utf-8"))
    reference = Path("03_实验与结果/results/bench/kws/continuous_noise_20261204/trigger_profile.json")
    profile = json.loads(reference.read_text(encoding="utf-8"))
    results, words, short, totals, mixed_results = [], [], [], [], []
    aggregate = defaultdict(list)
    with ZipFile(args.out / "board_records.zip", "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for model in args.model:
            for index, row in enumerate(metadata["test"], 1):
                name = row["meeting"]
                mic = row["microphones"][0]
                room = ROOM[name[0]]
                capture = args.work / f"{model}_{index}.txt"
                wav = args.work / "audio" / f"{name}.{mic}.wav"
                ends, triggers, logits, metrics = replay(capture, wav)
                outcome = score_recording({**row, "microphone": mic}, ends, triggers)
                annotations = outcome.pop("words")
                short_words = [word for word in annotations if word["end_ms"] - word["start_ms"] <= SHORT_MS]
                record = dict(model=model, room=room, **outcome, **metrics,
                              short_targets=len(short_words),
                              short_hits=sum(word["trigger_ms"] is not None for word in short_words))
                results.append(record)
                aggregate[model, room].append(record)
                words.extend(dict(model=model, room=room, meeting=name, **word) for word in annotations)
                short.extend(short_scores(model, name, ends, logits, row["targets"], profile))
                archive.write(capture, f"{model}/{name}.txt")
            capture = args.work / f"{model}_{len(metadata['test']) + 1}.txt"
            _, triggers, _, metrics = replay(capture, args.mixed / "continuous.wav")
            outcome = score_triggers(mixed, triggers)
            mixed_results.append(dict(model=model, target_hits=outcome["target_hits"],
                                      targets=outcome["target_clips"], mixed_hits=mixed_hits(outcome),
                                      false_triggers=outcome["negative_triggers"],
                                      extra_triggers=outcome["mixed_unmatched_triggers"], **metrics))
            archive.write(capture, f"{model}/mixed.txt")
    for (model, room), rows in sorted(aggregate.items()):
        totals.append(dict(model=model, room=room, meetings=len(rows),
                           **{key: sum(row[key] for row in rows) for key in
                              ("targets", "hits", "short_targets", "short_hits",
                               "false_triggers", "negative_seconds", "windows")},
                           classification_mean=np.average([item["classification_mean"] for item in rows],
                                                          weights=[item["windows"] for item in rows])))
    for name, rows in (("board_by_room", totals), ("board_by_meeting", results),
                       ("board_by_word", words), ("short_window_scores", short), ("board_mixed", mixed_results)):
        write(args.out / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
