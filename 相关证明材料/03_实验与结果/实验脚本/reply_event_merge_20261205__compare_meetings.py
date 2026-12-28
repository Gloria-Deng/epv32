"""Measure the endpoint merge on desk microphones and independent ICSI meetings."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import numpy as np

from merge_reply_events import HERE, merge
from compare_merge import remove_duplicates, scored_rows
from endpoint_features import ROOT, load_powers, receptive_fields
from endpoint_int8 import margin
from evaluate_endpoints import agreement_at, event_scores, load_reference
from fit_endpoints import meetings, audio_paths
from train_kws import load_quant_bundle
from train_kws_acoustic import ROOM, icsi_recordings


def tracks(args):
    if args.ami_plan:
        splits = json.loads(args.ami_plan.read_text(encoding="utf-8"))
        notes = meetings(args.ami, splits.get("ami", splits))
        available = audio_paths(args.ami_audio)
        for name, (targets, near) in notes["test"].items():
            yield available[name], dict(meeting=name, targets=targets, near=near, room=ROOM[name[0]],
                                        microphone="Array1-01")
    if args.icsi:
        names = {path.name.split(".")[0]: path for path in args.icsi_audio.glob("*.interaction.wav")}
        for row in icsi_recordings(args.icsi, sorted(names)):
            yield names[row["meeting"]], dict(row, room="ICSI Berkeley", microphone="headset_mix")


def compare(args):
    root = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    official, _, _ = load_quant_bundle(root)
    profile = json.loads((root / "trigger_profile.json").read_text(encoding="utf-8"))
    preset = HERE.parent / "reply_endpoints_20261205"
    choice = json.loads((preset / "selected.json").read_text(encoding="utf-8"))
    rows = []
    with np.load(preset / "endpoint_weights.npz") as weights:
        for wav, truth in tracks(args):
            name = truth["meeting"]
            power = load_powers(wav, args.cache)
            times = np.arange(1000, (len(power) - 1) * 10 + 1, 50)
            features = receptive_fields(power, times)
            coarse, original = load_reference(wav, name, args, official, profile)
            ends, strength, support, _ = event_scores((name, truth, times, features, coarse, original), margin(features, weights))
            selected = strength >= choice["add_at"]
            agreement = agreement_at(args, name, wav, ends[selected], official)
            proposals = ends[selected][agreement >= choice["agree_at"]]
            kept = original[support >= choice["keep_at"]]
            ordinary = remove_duplicates(kept, proposals)
            corrected, _ = merge(kept, proposals, power)
            scores = scored_rows(name, truth, coarse, {"official": original, "time_join": ordinary, "acoustic_join": corrected})
            for row in scores:
                print(row, flush=True)
                rows.append(row)
    with args.out.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("cache", "out", "ami", "ami-plan", "icsi", "icsi-audio"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--ami-audio", type=Path, nargs="+", default=())
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    compare(args)
