"""Compare two complete PYNQ-Z2 continuous WAV replays."""

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "flow")]

from kws_conversation import meeting_index, meeting_words, score_recording
from kws_stream_eval import captured_windows, summarize


def timing_rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.lstrip().startswith("{")
    ]


def compare_windows(before, after):
    rows = [captured_windows(path.read_text(encoding="utf-8-sig")) for path in (before, after)]
    for index, (old, new) in enumerate(zip(*rows, strict=True)):
        # Compare window position, EPV32 cycles, label, trigger and twelve scores.
        if (*old[:3], *old[4:7]) != (*new[:3], *new[4:7]):
            raise ValueError(f"{after.name}: changed window {index}")
    return rows[1]


def recognition(index, path, rows, args):
    if index == 1:
        result = summarize(args.manifest, path)
        mixed = [
            group for name, group in result["target_groups"].items() if name.startswith("mixed/")
        ]
        return {
            "hits": result["target_hits"],
            "targets": result["target_clips"],
            "mixed_hits": sum(group["hits"] for group in mixed),
            "mixed_targets": sum(group["targets"] for group in mixed),
            "negative_triggers": result["negative_triggers"],
            "mixed_unmatched_triggers": result["mixed_unmatched_triggers"],
        }
    meeting, microphone = args.meeting.split(".", 1)
    with ZipFile(args.annotations) as archive:
        targets = meeting_words(archive, meeting, meeting_index(archive)[meeting])
    ends = [int(row[1]) for row in rows]
    triggers = [int(row[1]) for row in rows if row[5] == "1"]
    result = score_recording(
        {"meeting": meeting, "microphone": microphone, "targets": targets}, ends, triggers
    )
    short = [word for word in result["words"] if word["end_ms"] - word["start_ms"] <= 275]
    return {
        "hits": result["hits"],
        "targets": result["targets"],
        "short_hits": sum(word["trigger_ms"] is not None for word in short),
        "short_targets": len(short),
        "negative_triggers": result["false_triggers"],
        "negative_seconds": result["negative_seconds"],
        "negative_triggers_per_hour": result["false_triggers"] * 3600 / result["negative_seconds"],
    }


def compare(args):
    old, new = (timing_rows(args.records / f"{version}_board.txt") for version in ("before", "after"))
    measured = (
        "board_elapsed_ms",
        "feature_compute_ms",
        "suffix_compute_ms",
        "wav_upload_ms",
        "ssh_execution_and_results_ms",
    )
    same = (
        "windows",
        "triggers",
        "clock_mhz",
        "feature_fft_frames",
        "suffix_fft_frames",
        "suffix_band_reductions",
        "inference_cycles",
        "event_cycles",
        "wav_uploads",
        "wav_upload_bytes",
    )
    output = []
    for index, (before, after) in enumerate(zip(old, new, strict=True), start=1):
        first, second = (args.records / f"{version}_windows_{index}.txt" for version in ("before", "after"))
        rows = compare_windows(first, second)
        for record in (before, after):
            if (record["feature_device"], record["classification_device"], record["trigger_device"]) != (
                "pynq_arm", "epv32", "epv32"
            ):
                raise ValueError("Use the board processing and trigger paths")
            if (record["reference_windows_compared"], record["reference_scores_compared"],
                record["reference_triggers_compared"]) != (len(rows), len(rows) * 12, len(rows)):
                raise ValueError("Computer comparison did not cover the complete recording")
        if any(before[key] != after[key] for key in same):
            raise ValueError(f"{second.name}: board runs differed in work performed")
        output.append({
            "recording": "continuous" if index == 1 else args.meeting,
            **{key: after[key] for key in same},
            "scores_compared": 12 * len(rows),
            **recognition(index, second, rows, args),
            **{f"{version}_{key}": record[key] for key in measured
               for version, record in (("before", before), ("after", after))},
            **{f"{key}_reduction_pct": 100 * (before[key] - after[key]) / before[key]
               for key in measured[:3]},
        })
    columns = list(dict.fromkeys(key for row in output for key in row))
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--meeting", default="IS1009a.Array1-01")
    parser.add_argument("--out", type=Path, required=True)
    compare(parser.parse_args())

