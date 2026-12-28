"""Choose a companion yes detector on development audio, then replay reserved recordings."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json

import numpy as np

from endpoint_features import ROOT, load_powers, receptive_fields
from endpoint_int8 import margin, propose_events
from fit_endpoints import audio_paths, meetings
from kws_conversation import score_recording
from kws_data import TARGET_CLASS, read_wav_pcm16
from kws_stream_eval import match_targets, score_triggers
from train_kws import load_quant_bundle
from train_kws_acoustic import ROOM, feature_crops, integer_logits, mixed_hits
from train_kws_phases import current_score
from train_kws_trigger import events_at


def recordings(args, metadata, split):
    available = audio_paths(args.audio)
    for meeting, (targets, near) in metadata[split].items():
        yield meeting, available[meeting], dict(meeting=meeting, microphone="Array1-01",
                                               targets=targets, near=near, room=ROOM[meeting[0]])
    for folder in args.command_dev if split == "development" else args.command_test:
        truth = json.loads((folder / "continuous_manifest.json").read_text(encoding="utf-8"))
        yield folder.name, folder / "continuous.wav", truth


def load_reference(wav, name, args, quantized, profile):
    path = args.cache / (name + "_official.npz")
    if not path.is_file():
        pcm = read_wav_pcm16(wav)
        samples = np.arange(16000, len(pcm)+1, 4000)
        ends = samples // 16
        scores = integer_logits(feature_crops(pcm, samples, "original"), quantized)
        events = events_at(ends.tolist(), current_score(scores, profile), profile["trigger"])
        np.savez_compressed(path, ends=ends, events=np.asarray(events, dtype=np.int64))
    with np.load(path) as data:
        return data["ends"], data["events"]


def inputs(args, metadata, split, quantized, profile):
    for name, wav, truth in recordings(args, metadata, split):
        power = load_powers(wav, args.cache)
        times = np.arange(1000, (len(power) - 1) * 10 + 1, 50)
        features = receptive_fields(power, times)
        ends, events = load_reference(wav, name, args, quantized, profile)
        yield name, truth, times, features, ends, events


def grade(truth, ends, events):
    if "room" in truth:
        value = score_recording(truth, ends, events)
        words = value["words"]
        short = [word for word in words if word["end_ms"] - word["start_ms"] <= 275]
        return dict(room=truth["room"], false=value["false_triggers"], hits=value["hits"], targets=value["targets"],
                    short_hits=sum(word["trigger_ms"] is not None for word in short), short_targets=len(short),
                    matched=[word["trigger_ms"] for word in words if word["trigger_ms"] is not None],
                    seconds=value["negative_seconds"])
    value = score_triggers(truth, events)
    return dict(room="mixed", false=int(value["negative_triggers"]), hits=value["target_hits"],
                targets=value["target_clips"], mixed=mixed_hits(value),
                extra=int(value["mixed_unmatched_triggers"]),
                matched=[time for _, time in match_targets(truth, events) if time is not None])


def event_scores(row, margins):
    _, truth, times, _, ends, existing = row
    return (*propose_events(times, margins, existing), grade(truth, ends, existing))


def agreement_at(args, name, wav, times, quantized):
    if not times.size:
        return np.empty(0, dtype=np.int16)
    location = args.cache / (name + "_agreement.npz")
    prior = {}
    if location.is_file():
        with np.load(location) as stored:
            prior = dict(zip(stored["times"], stored["margins"], strict=True))
    missing = np.array(sorted(set(times).difference(prior)), dtype=np.int64)
    if missing.size:
        pcm = read_wav_pcm16(wav)
        raw = integer_logits(feature_crops(pcm, missing * 16, "original"), quantized).astype(np.int16)
        difference = raw[:, TARGET_CLASS] - np.delete(raw, TARGET_CLASS, axis=1).max(axis=1)
        prior.update(zip(missing, difference, strict=True))
        np.savez_compressed(location, times=np.array(list(prior)), margins=np.array(list(prior.values())))
    return np.array([prior[time] for time in times], dtype=np.int16)


def official_strength(wav, events, quantized, profile):
    if not len(events):
        return np.empty(0, dtype=np.int16)
    history = np.maximum(1000, events[:, None] - np.array([500, 250, 0]))
    times, indices = np.unique(history, return_inverse=True)
    batch = feature_crops(read_wav_pcm16(wav), times * 16, "original")
    raw = integer_logits(batch, quantized)
    return current_score(raw[indices.ravel()], profile)[2::3]


def combine(times, strengths, existing, support, add_at, keep_at, verification=None, agree_at=-128):
    kept = existing[support >= keep_at]
    admitted = strengths >= add_at
    if verification is not None:
        admitted &= verification >= agree_at
    potential = times[admitted]
    # Original events take precedence over nearby endpoint proposals.
    where = np.searchsorted(kept, potential - 1000)
    collision = np.r_[kept, np.iinfo(np.int64).max][where] <= potential + 250
    allowed = -1000
    additions = []
    for time in potential[~collision]:
        if time >= allowed:
            additions.append(time)
            allowed = time + 1250
    return np.sort(np.r_[kept, np.asarray(additions, dtype=np.int64)])


def candidate_quality(before, after):
    rooms = defaultdict(lambda: [0, 0, 0])
    mixed_ok = True
    for origin, result in zip(before, after, strict=True):
        if origin["room"] == "mixed":
            mixed_ok &= (result["hits"] >= origin["hits"] and result["mixed"] >= origin["mixed"]
                         and result["false"] <= origin["false"] and result["extra"] <= origin["extra"])
        else:
            group = rooms[origin["room"]]
            group[0] += result["short_hits"] - origin["short_hits"]
            group[1] += result["hits"] - origin["hits"]
            group[2] += result["false"] - origin["false"]
    permitted = mixed_ok and all(change[2] <= 0 for change in rooms.values())
    return (int(permitted), sum(g[0] for g in rooms.values()), sum(g[1] for g in rooms.values()),
            -sum(g[2] for g in rooms.values())), dict(rooms)


def select(args, models, development, metadata, quantized):
    out = args.results
    sources = {name: wav for name, wav, _ in recordings(args, metadata, "development")}
    best, rows = None, []
    for model in models:
        with np.load(model) as weights:
            identified = [event_scores(row, margin(row[3], weights)) for row in development]
        before = [record[3] for record in identified]
        peaks = np.concatenate([p[1] for p in identified])
        recall = [int(x) for row, (_, _, support, scored) in zip(development, identified, strict=True)
                  for time, x in zip(row[5], support, strict=True) if time in scored["matched"]]
        adds = np.unique(np.r_[np.percentile(peaks, [97, 98, 99, 99.5, 99.7, 99.85, 99.93, 99.97, 100]),
                               int(peaks.max()) + 1].astype(np.int64))
        keeps = np.unique(np.r_[[-2**31], np.percentile(recall, [0, 5, 10, 20, 30])].astype(np.int64))
        confirmed = []
        for row, (times, strengths, *_) in zip(development, identified, strict=True):
            needed = strengths >= adds[0]
            alignment = np.full(len(times), -32768, dtype=np.int16)
            alignment[needed] = agreement_at(args, row[0], sources[row[0]], times[needed], quantized)
            confirmed.append(alignment)
        for add in adds:
            for keep, agree in ((k, v) for k in keeps for v in (-128, -3, 0, 4, 9, 15)):
                after = [grade(row[1], row[4], combine(p[0], p[1], row[5], p[2], add, keep, v, agree))
                         for row, p, v in zip(development, identified, confirmed, strict=True)]
                rank, findings = candidate_quality(before, after)
                entry = dict(model=str(model.parent.relative_to(args.models)),
                             add_at=int(add), keep_at=int(keep), agree_at=agree, ranking=rank, rooms=findings)
                rows.append(entry)
                if best is None or rank > best[0]:
                    best = (rank, entry, model)
    (out / "development_grid.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "selected.json").write_text(json.dumps(best[1], indent=2), encoding="utf-8")
    print(best[1], flush=True)
    return best[1], best[2]


def score(args, profile, quantized, metadata, selection, model):
    rows = []
    sources = {name: wav for name, wav, _ in recordings(args, metadata, "test")}
    with np.load(model) as weights:
        for name, truth, times, features, ends, events in inputs(args, metadata, "test", quantized, profile):
            evaluated = margin(features, weights)
            times, margins, support, previous = event_scores((name, truth, times, features, ends, events), evaluated)
            needed = margins >= selection["add_at"]
            verified = np.full(len(times), -32768, dtype=np.int16)
            verified[needed] = agreement_at(args, name, sources[name], times[needed], quantized)
            fired = combine(times, margins, events, support, selection["add_at"], selection["keep_at"],
                            verified, selection["agree_at"])
            proposed = grade(truth, ends, fired)
            confirmed = grade(truth, ends, events[support >= selection["keep_at"]])
            strengths = official_strength(sources[name], events, quantized, profile)
            good = (support >= selection["keep_at"]) | (strengths >= profile["trigger"]["strong_margin"])
            keep_strong = grade(truth, ends, events[good])
            for title, outcome in (("official", previous), ("endpoint", proposed),
                                   ("confirmation_only", confirmed), ("keep_strong", keep_strong)):
                row = dict(recording=name, version=title, **outcome)
                row.pop("matched")
                rows.append(row)
                print(row, flush=True)
    with (args.results / "held_by_recording.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "ami", "cache", "models", "results"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("audio", "command-dev", "command-test"):
        parser.add_argument("--" + name, type=Path, action="append", required=True)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    plan = plan.get("ami", plan)
    metadata = meetings(args.ami, plan)
    bundle = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
    q, _, _ = load_quant_bundle(bundle)
    profile = json.loads((bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    if args.test:
        selection = json.loads((args.results / "selected.json").read_text(encoding="utf-8"))
        score(args, profile, q, metadata, selection, args.models / selection["model"] / "endpoint_weights.npz")
    else:
        prepared = list(inputs(args, metadata, "development", q, profile))
        select(args, sorted(args.models.glob("*/*/endpoint_weights.npz")), prepared, metadata, q)


if __name__ == "__main__":
    main()
