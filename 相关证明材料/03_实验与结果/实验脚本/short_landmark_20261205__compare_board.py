"""Score full, board-triggered meeting and mixed-noise replays."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from kws_conversation import meeting_index, score_recording
from kws_data import SAMPLE_RATE, open_pcm_wav
from kws_idiap_diagnosis import changed_false_triggers, timed_words
from kws_stream_eval import captured_windows, summarize
from train_kws_acoustic import ROOM, SHORT_MS, groups


def metrics(path, wav):
    transcript = path.read_text(encoding="utf-8-sig")
    if "KWS_TRIGGER_DEVICE=epv32" not in transcript.splitlines():
        raise ValueError(f"{path.name}: no device trigger")
    rows = captured_windows(transcript)
    ends = np.array([int(row[1]) for row in rows])
    triggers = [int(row[1]) for row in rows if row[5] == "1"]
    with open_pcm_wav(wav) as audio:
        samples = (audio.getnframes() * SAMPLE_RATE + audio.getframerate() - 1) // audio.getframerate()
    expected = np.arange(SAMPLE_RATE, samples + 1, SAMPLE_RATE // 4) * 1000 // SAMPLE_RATE
    if not np.array_equal(ends, expected):
        raise ValueError(f"{wav.name}: missing board windows")
    cycles = np.array([int(row[2]) for row in rows])
    return ends, triggers, {
        "windows": len(rows),
        "scores": len(rows) * 12,
        "mean_classification_cycles": cycles.mean(),
        "p95_classification_cycles": np.percentile(cycles, 95),
    }


def meeting_metrics(model, recording, microphone, ends, triggers, measure, expected):
    observed = score_recording({**recording, "microphone": microphone}, ends, triggers)
    if any(observed[key] != expected[key] for key in ("hits", "false_triggers", "words")):
        raise ValueError(f"{model}: board and computer meeting scores disagree for {observed['meeting']}")
    short = [word for word in observed["words"] if word["end_ms"] - word["start_ms"] <= SHORT_MS]
    latencies = [word["trigger_ms"] - word["start_ms"] for word in observed["words"]
                 if word["trigger_ms"] is not None]
    return {
        "model": model, "room": ROOM[observed["meeting"][0]], "file": observed["meeting"],
        "hits": observed["hits"], "targets": observed["targets"],
        "short_hits": sum(word["trigger_ms"] is not None for word in short),
        "short_targets": len(short), "false_triggers": observed["false_triggers"],
        "negative_seconds": observed["negative_seconds"],
        "hit_latency_ms": " ".join(map(str, latencies)), **measure,
    }, observed["words"]


def mixed_metrics(model, capture, manifest, measure, expected):
    observed = summarize(manifest, capture)
    keys = ("target_hits", "target_clips", "negative_triggers", "mixed_unmatched_triggers", "target_groups")
    for key in keys:
        if observed[key] != expected[key]:
            raise ValueError(f"{model}: board and computer command scores disagree for {key}")
    mixed = [row for name, row in observed["target_groups"].items() if name.startswith("mixed/")]
    return {
        "model": model, "room": "", "file": "continuous",
        "hits": observed["target_hits"], "targets": observed["target_clips"],
        "mixed_hits": sum(row["hits"] for row in mixed),
        "mixed_targets": sum(row["targets"] for row in mixed),
        "false_triggers": observed["negative_triggers"],
        "extra_triggers_with_targets": observed["mixed_unmatched_triggers"],
        "negative_seconds": observed["negative_seconds"], **measure,
    }


def write_csv(path, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def describe_false_changes(annotations, recordings, false_events):
    output = []
    with ZipFile(annotations) as archive:
        participants = meeting_index(archive)
        for name in recordings:
            words = timed_words(archive, name, participants[name])
            reference = false_events["reference", name]
            for model in ("landmark", "control"):
                added, removed = changed_false_triggers(reference, false_events[model, name], 500)
                for status, times in (("added", added), ("removed", removed)):
                    for fired in times:
                        speech = [word for word in words if word[1] >= fired - 1000 and word[0] < fired]
                        nearby = min(speech, key=lambda word: abs(word[1] - (fired - 180)), default=None)
                        output.append({
                            "model": model, "meeting": name, "change": status, "trigger_ms": fired,
                            "nearby_word": nearby[2] if nearby else "",
                            "word_start_ms": nearby[0] if nearby else "",
                            "word_end_ms": nearby[1] if nearby else "",
                        })
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "out", "ami", "icsi", "mixed"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--computer", type=Path, default=REPORT / "computer")
    opt = cli.parse_args()
    plan = REPORT / "meeting_plan.json"
    recordings = groups(SimpleNamespace(ami=opt.ami, icsi=opt.icsi, meeting_plan=plan))["test"]
    totals, all_words, false_events = [], [], {}
    for model, evaluation in (("reference", "official.json"),
                              ("landmark", "landmark.json"),
                              ("control", "frication_retrained.json")):
        expected = json.loads((opt.computer / evaluation).read_text(encoding="utf-8"))
        meetings = {row["meeting"]: row for row in expected["meeting"]}
        for index, recording in enumerate(recordings, 1):
            mic = recording["microphones"][0]
            wav = opt.work / "audio" / f'{recording["meeting"]}.{mic}.wav'
            capture = opt.work / f"{model}_windows_{index}.txt"
            ends, triggers, measure = metrics(capture, wav)
            record, words = meeting_metrics(model, recording, mic, ends, triggers, measure,
                                            meetings[recording["meeting"]])
            totals.append(record)
            name = recording["meeting"]
            false_events[model, name] = set(triggers) - {word["trigger_ms"] for word in words}
            all_words.extend({"model": model, "meeting": name, **word} for word in words)
        capture = opt.work / f"{model}_windows_{len(recordings) + 1}.txt"
        _, _, measure = metrics(capture, opt.mixed / "continuous.wav")
        totals.append(mixed_metrics(model, capture, opt.mixed / "continuous_manifest.json", measure,
                                    expected["command"][0]))
    write_csv(opt.out / "board_by_recording.csv", totals)
    write_csv(opt.out / "board_by_word.csv", all_words)
    rooms = [record["meeting"] for record in recordings]
    changes = describe_false_changes(opt.ami, rooms, false_events)
    if changes:
        write_csv(opt.out / "changed_false_triggers.csv", changes)
    for model in dict.fromkeys(record["model"] for record in totals):
        for room in ("Idiap", "Edinburgh", "TNO", ""):
            matches = [row for row in totals if row["room"] == room and row["model"] == model]
            values = {key: sum(row[key] for row in matches) for key in (
                "hits", "targets", "false_triggers", "windows", "scores", "negative_seconds")}
            if room:
                values["short_hits"] = sum(row["short_hits"] for row in matches)
                values["short_targets"] = sum(row["short_targets"] for row in matches)
                values["false_per_hour"] = values["false_triggers"] * 3600 / values["negative_seconds"]
            else:
                for key in ("mixed_hits", "mixed_targets", "extra_triggers_with_targets"):
                    values[key] = matches[0][key]
            print(model, room or "mixed", values)


if __name__ == "__main__":
    main()

