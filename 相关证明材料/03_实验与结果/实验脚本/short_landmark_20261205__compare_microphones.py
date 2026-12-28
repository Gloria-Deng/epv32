"""Compare short replies on simultaneous headset and array microphones."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from kws_data import TARGET_CLASS
from train_kws_acoustic import SHORT_MS, groups
from train_kws_phases import current_score


def peaks(path, words, profile):
    with np.load(path) as stored:
        ends, raw = stored["ends"], stored["original"]
    trigger = current_score(raw, profile)
    margin = raw[:, TARGET_CLASS].astype(np.int16) - np.delete(raw, TARGET_CLASS, axis=1).max(axis=1)
    results = {}
    for i, word in enumerate(words):
        start, stop = word["start_ms"], word["end_ms"]
        if stop - start > SHORT_MS:
            continue
        last = stop + 500
        if i + 1 < len(words):
            last = min(last, words[i + 1]["start_ms"] + 99)
        mask = (ends >= start + 100) & (ends <= last)
        if mask.any():
            results[i] = (int(margin[mask].max()), int(trigger[mask].max()))
    return results


def paired(args):
    plan = groups(SimpleNamespace(ami=args.ami, icsi=args.icsi, meeting_plan=args.meeting_plan))
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    output = []
    for split in ("train", "development"):
        for row in plan[split]:
            name = row["meeting"]
            if len(row.get("microphones", ("Mix-Headset", "Array1-01"))) == 1:
                continue
            array_mic = "Array2-02" if name == "IS1007d" else "Array1-01"
            head, far = [args.cache / f"{name}.{mic}.npz" for mic in ("Mix-Headset", array_mic)]
            if not head.is_file() or not far.is_file():
                continue
            head_values = peaks(head, row["targets"], profile)
            far_values = peaks(far, row["targets"], profile)
            for i in sorted(head_values.keys() & far_values.keys()):
                word = row["targets"][i]
                output.append(dict(split=split, meeting=name, array_microphone=array_mic,
                                   speaker=word["speaker"], start_ms=word["start_ms"],
                                   end_ms=word["end_ms"], overlaps=int(word["overlaps"]),
                                   headset_yes_margin=head_values[i][0], array_yes_margin=far_values[i][0],
                                   headset_trigger_score=head_values[i][1], array_trigger_score=far_values[i][1]))
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for overlap in (0, 1):
        rows = [item for item in output if item["overlaps"] == overlap]
        for mic in ("headset", "array"):
            yes = sum(item[f"{mic}_yes_margin"] > 0 for item in rows)
            weak = sum(item[f"{mic}_trigger_score"] >= profile["trigger"]["weak_margin"] for item in rows)
            print(overlap, mic, len(rows), "top", yes, "weak", weak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("ami", "icsi", "cache", "profile", "meeting-plan", "out"):
        parser.add_argument("--" + argument, type=Path, required=True)
    paired(parser.parse_args())

