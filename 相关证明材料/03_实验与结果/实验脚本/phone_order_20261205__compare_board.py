"""Compare fixed EPV32 replays by annotated meeting and by mixed noise."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from kws_conversation import score_recording
from kws_data import SAMPLE_RATE, TARGET_CLASS, open_pcm_wav
from kws_stream_eval import captured_windows, summarize
from train_kws_acoustic import ROOM, SHORT_MS, groups
from train_kws_phases import current_score


def replay(path, wav):
    raw = path.read_text(encoding="utf-8-sig")
    if "KWS_TRIGGER_DEVICE=epv32" not in raw.splitlines():
        raise ValueError(f"{path.name} has no EPV32 trigger output")
    rows = captured_windows(raw)
    ends = np.array([int(row[1]) for row in rows])
    with open_pcm_wav(wav) as audio:
        rate = audio.getframerate()
        samples = (audio.getnframes() * SAMPLE_RATE + rate - 1) // rate
    expected = np.arange(SAMPLE_RATE, samples+1, SAMPLE_RATE // 4) * 1000 // SAMPLE_RATE
    if not np.array_equal(ends, expected):
        raise ValueError(f"{path.name} does not cover {wav.name}")
    triggers = [int(row[1]) for row in rows if row[5] == "1"]
    cycles = np.array([int(row[2]) for row in rows])
    logits = np.array([row[6].split() for row in rows], dtype=np.int16)
    return ends, triggers, logits, dict(windows=len(rows), classification_mean=cycles.mean(),
                                classification_p95=np.percentile(cycles, 95))


def write(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(key for record in records for key in record))
        csvfile = csv.DictWriter(stream, fieldnames=fields)
        csvfile.writeheader()
        csvfile.writerows(records)


def short_scores(model, meeting, ends, logits, annotated, profile):
    prediction = logits[:, TARGET_CLASS] - np.delete(logits, TARGET_CLASS, axis=1).max(axis=1)
    trigger = current_score(logits, profile)
    result = []
    for i, word in enumerate(annotated):
        start, stop = word["start_ms"], word["end_ms"]
        if stop - start > SHORT_MS:
            continue
        last = min(stop + 500, int(ends[-1]))
        if i + 1 < len(annotated):
            last = min(last, annotated[i+1]["start_ms"] + 99)
        idx = (ends >= max(1000, start + 100)) & (ends <= last)
        if idx.any():
            result.append(dict(model=model,meeting=meeting,speaker=word["speaker"],
                               start_ms=start,end_ms=stop,overlaps=word["overlaps"],
                               max_yes_margin=prediction[idx].max(), peak_trigger=trigger[idx].max()))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "out", "ami", "icsi", "mixed", "evaluation"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--candidate", required=True)
    args = cli.parse_args()
    meta = groups(SimpleNamespace(ami=args.ami, icsi=args.icsi, meeting_plan=REPORT / "meeting_plan.json"))["test"]
    profile = json.loads((ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204/trigger_profile.json")
                         .read_text(encoding="utf-8"))
    totals, words, rooms, short_peaks = [], [], [], []
    for model, reported in (("reference","published"), ("control","frication"), ("candidate",args.candidate)):
        integer = json.loads((args.evaluation / f"{reported}.json").read_text(encoding="utf-8"))
        by_meeting = {row["meeting"]: row for row in integer["meeting"]}
        for i, row in enumerate(meta, 1):
            mic = row["microphones"][0]
            wav = args.work / "audio" / f'{row["meeting"]}.{mic}.wav'
            ends, triggers, logits, metrics = replay(args.work / f"{model}_windows_{i}.txt", wav)
            actual = score_recording({**row,"microphone":mic}, ends, triggers)
            valid = by_meeting[row["meeting"]]
            for key in ("words", "targets", "hits", "false_triggers"):
                if actual[key] != valid[key]:
                    raise ValueError(f'{model}, {row["meeting"]}: {key} differs from integer comparison')
            short = [word for word in actual["words"] if word["end_ms"] - word["start_ms"] <= SHORT_MS]
            totals.append(dict(model=model, room=ROOM[row["meeting"][0]], meeting=row["meeting"],
                               hits=actual["hits"], targets=actual["targets"], short_targets=len(short),
                               short_hits=sum(word["trigger_ms"] is not None for word in short),
                               false_triggers=actual["false_triggers"], negative_seconds=actual["negative_seconds"],
                               **metrics))
            words.extend(dict(model=model, meeting=row["meeting"], **word) for word in actual["words"])
            short_peaks.extend(short_scores(model, row["meeting"], ends, logits, row["targets"], profile))
        capture = args.work / f"{model}_windows_{len(meta)+1}.txt"
        _, _, _, metrics = replay(capture, args.mixed / "continuous.wav")
        actual = summarize(args.mixed / "continuous_manifest.json", capture)
        keys = ("target_hits", "target_clips", "negative_triggers", "mixed_unmatched_triggers", "target_groups")
        if any(actual[key] != integer["command"][0][key] for key in keys):
            raise ValueError(f"{model}: mixed recording differs from integer comparison")
        mixed = [v for key, v in actual["target_groups"].items() if key.startswith("mixed/")]
        totals.append(dict(model=model,room="mixed",meeting="continuous",hits=actual["target_hits"],
                           targets=actual["target_clips"], false_triggers=actual["negative_triggers"],
                           mixed_hits=sum(v["hits"] for v in mixed),mixed_targets=sum(v["targets"] for v in mixed),
                           extra_triggers=actual["mixed_unmatched_triggers"],**metrics))
        for name in ("Idiap","Edinburgh","TNO"):
            subset = [r for r in totals if r["model"] == model and r["room"] == name]
            counts = {key: sum(row[key] for row in subset) for key in (
                "hits","targets","short_hits","short_targets","false_triggers","negative_seconds","windows")}
            rooms.append(dict(model=model,room=name,**counts,
                              false_per_hour=3600*counts["false_triggers"]/counts["negative_seconds"]))
        print(model, [row for row in rooms if row["model"]==model], totals[-1], flush=True)
    write(args.out / "board_by_recording.csv", totals)
    write(args.out / "board_by_room.csv", rooms)
    write(args.out / "board_by_word.csv", words)
    write(args.out / "short_trigger_scores.csv", short_peaks)


if __name__ == "__main__":
    main()

