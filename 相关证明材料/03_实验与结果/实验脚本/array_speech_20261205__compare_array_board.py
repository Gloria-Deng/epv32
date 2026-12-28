"""Compare complete PYNQ-Z2 replays with the integer reference on the same array views."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_array import MODES, analyze, read_scores, subject_recordings, summaries, write_table
from kws_stream_eval import captured_windows, summarize


def board_rows(path):
    transcript = path.read_text(encoding="utf-8-sig")
    rows = captured_windows(transcript)
    return (np.asarray([int(row[1]) for row in rows]),
            np.asarray([[int(value) for value in row[6].split()] for row in rows]),
            [int(row[1]) for row in rows if row[5] == "1"],
            sum(int(row[2]) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ami", "groups", "bundle", "cache", "captures", "mixed", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=MODES[1:], required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(args.groups.read_text(encoding="utf-8"))
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    records, words = [], []
    for index, row in enumerate(subject_recordings(groups, "test", args.ami), start=1):
        for mode in ("mono", args.mode):
            name = f"{row['meeting']}.{mode}"
            ends, scores, events, cycles = board_rows(args.captures / f"{mode}_board_{index}.txt")
            reference_ends, reference_scores = read_scores(args.cache / f"{name}.npz")
            if not np.array_equal(ends, reference_ends) or not np.array_equal(scores, reference_scores):
                raise ValueError(f"{name}: complete integer scores differ from the board replay")
            measured, detailed, simulated = analyze(row, scores, ends, profile, mode)
            if events != list(simulated):
                raise ValueError(f"{name}: integer score timing differs from the board replay")
            measured.update(windows=len(ends), cycles=cycles, cycles_per_window=cycles / len(ends))
            records.append(measured)
            words.extend(detailed)
    write_table(args.out / "meetings.csv", records)
    write_table(args.out / "rooms.csv", summaries(records))
    write_table(args.out / "words.csv", words)
    measured = summarize(args.mixed, args.captures / "mixed_board.txt")
    (args.out / "mixed_result.json").write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print("Complete captures", len(records), "matched scores", 12 * sum(item["windows"] for item in records))


if __name__ == "__main__":
    main()
