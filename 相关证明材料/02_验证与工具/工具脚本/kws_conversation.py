"""Train and evaluate keyword detection on speaker-disjoint AMI conversations."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import re
from itertools import product
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from kws_data import CLASSES, SAMPLE_RATE, TARGET_CLASS, open_pcm_wav
from select_kws_events import predict, trigger_times, window_features
from train_kws_trigger import design, events_at, fit_network, network_score, profile_settings


SPLITS = {
    "train": ("IN1008", "EN2006a"),
    "development": ("EN2009b", "IN1001"),
    "test": ("EN2001b", "EN2004a", "EN2002a"),
}
MICS = ("Mix-Headset", "Array1-01")
UNKNOWN = CLASSES.index("unknown")


def meeting_index(archive):
    return {entry.attrib["observation"]: entry for entry in
            ElementTree.fromstring(archive.read("corpusResources/meetings.xml"))}


def meeting_words(archive, meeting, participants):
    targets = []
    for person in participants:
        agent = person.attrib["nxt_agent"]
        try:
            words = archive.read(f"words/{meeting}.{agent}.words.xml")
        except KeyError as exc:
            raise ValueError(f"Missing word timings for {meeting} {agent}") from exc
        for word in ElementTree.fromstring(words):
            if word.tag == "w" and (word.text or "").lower() == "yes":
                targets.append({"speaker": person.attrib["global_name"],
                                "start_ms": round(float(word.attrib["starttime"]) * 1000),
                                "end_ms": round(float(word.attrib["endtime"]) * 1000)})
    return sorted(targets, key=lambda word: word["start_ms"])


def data_index(root):
    with ZipFile(root / "ami_public_manual_1.6.2.zip") as archive:
        meetings = meeting_index(archive)
        result = {}
        used = set()
        for split, identities in SPLITS.items():
            speakers = set()
            rows = []
            for meeting in identities:
                entry = meetings[meeting]
                speakers.update(participant.attrib["global_name"] for participant in entry)
                targets = meeting_words(archive, meeting, entry)
                rows.extend({"meeting": meeting, "microphone": mic, "targets": targets} for mic in MICS)
            if speakers & used:
                raise ValueError(f"{split} shares speakers with an earlier group")
            used.update(speakers)
            result[split] = rows
        return result


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    index = data_index(args.audio)
    for row in index[args.split]:
        if args.meeting and row["meeting"] not in args.meeting:
            continue
        key = f"{row['meeting']}.{row['microphone']}"
        wav = args.audio / (key + ".wav")
        destination = args.out / (key + ".npz")
        if destination.is_file():
            continue
        ends, features = window_features(wav, not args.raw_logmel, standard_mel=args.standard_mel)
        np.savez_compressed(destination, ends=np.asarray(ends), x=features)
        print(key, len(ends), len(row["targets"]), flush=True)
    (args.out / "recordings.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def recordings(cache, split, meetings=()):
    manifest = json.loads((cache / "recordings.json").read_text(encoding="utf-8"))
    for row in manifest[split]:
        if meetings and row["meeting"] not in meetings:
            continue
        key = f"{row['meeting']}.{row['microphone']}"
        with np.load(cache / (key + ".npz")) as data:
            yield row, data["ends"], data["x"]


def window_labels(ends, targets):
    labels = np.zeros(len(ends), dtype=np.int8)
    for word in targets:
        start, stop = word["start_ms"], word["end_ms"]
        labels[(start - 100 <= ends) & (ends <= stop + 900)] = -1
    for word in targets:
        start, stop = word["start_ms"], word["end_ms"]
        labels[(start + 100 <= ends) & (ends <= stop + 350)] = 1
    return labels


def augment(args):
    rng = np.random.default_rng(20261221)
    features, labels = [], []
    for row, ends, x in recordings(args.cache, "train"):
        label = window_labels(ends, row["targets"])
        positive = np.flatnonzero(label == 1)
        negative = np.flatnonzero(label == 0)
        logits = predict(args.bundle, x).astype(np.int16)
        rival = np.max(np.delete(logits, TARGET_CLASS, axis=1), axis=1)
        margin = logits[:, TARGET_CLASS] - rival
        difficult = negative[np.argsort(margin[negative])[-min(900, len(negative)):]]
        common = rng.choice(negative, size=min(1400, len(negative)), replace=False)
        negative = np.union1d(difficult, common)
        features.extend((np.repeat(x[positive], 4, axis=0), x[negative]))
        labels.extend((np.full(4 * len(positive), TARGET_CLASS), np.full(len(negative), UNKNOWN)))
        print(row["meeting"], row["microphone"], len(positive), len(negative), flush=True)
    np.savez_compressed(args.out, x=np.concatenate(features), labels=np.concatenate(labels))


def score_recording(row, ends, triggers):
    hits = []
    covered = max(0, int(ends[-1]) - 1000)
    target_time = 0
    times = np.asarray(triggers)
    for index, word in enumerate(row["targets"]):
        start = max(1000, word["start_ms"] + 100)
        stop = min(int(ends[-1]), word["end_ms"] + 500)
        if index + 1 < len(row["targets"]):
            stop = min(stop, row["targets"][index + 1]["start_ms"] + 99)
        if stop < start:
            continue
        target_time += stop - start + 1
        first = int(np.searchsorted(times, start))
        hits.append({**word, "trigger_ms": int(times[first]) if first < len(times) and times[first] <= stop else None})
    matched = sum(word["trigger_ms"] is not None for word in hits)
    false = len(triggers) - matched
    negative_seconds = (covered - target_time) / 1000
    return {"meeting": row["meeting"], "microphone": row["microphone"], "targets": len(hits), "hits": matched,
            "false_triggers": false, "negative_seconds": negative_seconds, "words": hits}


def score_board(args):
    from kws_stream_eval import captured_windows

    meeting, mic = args.wav.stem.split(".", 1)
    with ZipFile(args.annotations) as archive:
        targets = meeting_words(archive, meeting, meeting_index(archive)[meeting])
    transcript = args.capture.read_text(encoding="utf-8-sig")
    rows = captured_windows(transcript)
    step = re.search(r"^KWS_HOP_MS=(\d+)$", transcript, re.M)
    if step is None:
        raise ValueError("The capture must include the window step in milliseconds")
    hop = int(step[1])
    ends = np.asarray([int(row[1]) for row in rows])
    with open_pcm_wav(args.wav) as audio:
        rate = audio.getframerate()
        samples = (audio.getnframes() * SAMPLE_RATE + rate - 1) // rate
    expected = np.arange(SAMPLE_RATE, samples + 1, SAMPLE_RATE * hop // 1000, dtype=np.int64) * 1000 // SAMPLE_RATE
    if not np.array_equal(expected, ends):
        raise ValueError("Board windows do not cover the supplied meeting recording")
    fired = [int(row[1]) for row in rows if int(row[5])]
    result = score_recording({"meeting": meeting, "microphone": mic, "targets": targets}, ends, fired)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{meeting} {mic}: {len(ends)} board windows, {result['hits']}/{result['targets']} words, "
          f"{result['false_triggers']} false events in {result['negative_seconds']:.3f} seconds")


def by_device(rows):
    groups = {}
    for mic in MICS:
        group = [row for row in rows if row["microphone"] == mic]
        values = {key: sum(row[key] for row in group) for key in
                  ("targets", "hits", "false_triggers", "negative_seconds")}
        values["false_per_hour"] = values["false_triggers"] * 3600 / values["negative_seconds"]
        delays = [word["trigger_ms"] - word["start_ms"] for row in group for word in row["words"]
                  if word["trigger_ms"] is not None]
        values["p95_delay_ms"] = float(np.percentile(delays, 95)) if delays else None
        groups[mic] = values
    return groups


def replay(bundle, profile, cache, split, meetings=()):
    output = []
    for row, ends, x in recordings(cache, split, meetings):
        output.append(score_recording(row, ends, trigger_times(ends, predict(bundle, x), profile["trigger"])))
    return {"devices": by_device(output), "recordings": output}


def evaluate(args):
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if args.capture:
        from kws_stream_eval import captured_windows

        indexed = json.loads((args.cache / "recordings.json").read_text(encoding="utf-8"))[args.split]
        take = next(row for row in indexed if f"{row['meeting']}.{row['microphone']}" == args.capture.stem)
        windows = captured_windows(args.capture.read_text(encoding="utf-8"))
        ends = np.asarray([int(w[1]) for w in windows])
        result = score_recording(take, ends, [int(w[1]) for w in windows if w[5] == "1"])
    else:
        result = replay(args.bundle, profile, args.cache, args.split, args.meeting)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result.get("devices", {k: v for k, v in result.items() if k != "words"}), flush=True)


def tune(args):
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    network = profile["trigger"]["score_network"]
    dev = list(recordings(args.cache, "development"))
    params = [np.asarray(network[name]) for name in ("weights", "bias", "output", "output_bias")]
    margins = [network_score(design(predict(args.bundle, x), network["history"]), *params) for _, _, x in dev]
    reported = json.loads(args.baseline.read_text(encoding="utf-8"))
    caps = {mic: row["false_triggers"] for mic, row in reported["devices"].items()}
    choices = []
    for span in (2, 3):
        best = None
        for candidate in profile_settings(np.concatenate(margins), (2, 3, 4, 5)):
            if span == 3:
                candidate["confirmation_span"] = 3
            rows = [score_recording(row, ends, events_at(ends, margin, candidate))
                    for (row, ends, _), margin in zip(dev, margins, strict=True)]
            devices = by_device(rows)
            if any(devices[mic]["false_triggers"] > caps[mic] for mic in MICS):
                continue
            rank = (sum(row["hits"] for row in devices.values()), min(row["hits"] for row in devices.values()),
                    -sum(row["false_triggers"] for row in devices.values()))
            if best is None or rank > best["rank"]:
                best = {"rank": rank, "span": span, "devices": devices, "trigger": {**candidate, "score_network": network}}
        if best:
            choices.append(best)
            print(span, best["devices"], flush=True)
    selected = max(choices, key=lambda choice: choice["rank"])
    args.out.write_text(json.dumps({**profile, "trigger": selected["trigger"], "caps": caps,
                                    "selected": selected, "candidates": choices}, indent=2) + "\n", encoding="utf-8")


def fit(args):
    reported = json.loads(args.baseline.read_text(encoding="utf-8"))
    caps = {mic: min(stats["false_triggers"], int(11.63 * stats["negative_seconds"] / 3600))
            for mic, stats in reported["devices"].items()}
    print("Development false trigger caps", caps, flush=True)
    train, dev = ((list(recordings(args.cache, split))) for split in ("train", "development"))
    results, chosen = [], None
    for bundle in args.bundles:
        train_input = [design(predict(bundle, x), 3) for row, ends, x in train]
        train_labels = [window_labels(ends, row["targets"]) for row, ends, x in train]
        dev_inputs = [design(predict(bundle, x), 3) for row, ends, x in dev]
        best = None
        for reg, seed in product((0.003, 0.03), (20261221, 20261222)):
            weight, bias, output, out_bias = fit_network(np.concatenate(train_input), np.concatenate(train_labels),
                                                         reg, seed=seed)
            margins = [network_score(x, weight, bias, output, out_bias) for x in dev_inputs]
            network = {"history": 3, "weights": weight.tolist(), "bias": bias.tolist(),
                       "output": output.tolist(), "output_bias": out_bias}
            for rule in profile_settings(np.concatenate(margins), (2, 3, 4, 5, 6)):
                reports = [score_recording(row, ends, events_at(ends, margin, rule))
                           for (row, ends, _), margin in zip(dev, margins, strict=True)]
                grouped = by_device(reports)
                if any(row["false_triggers"] > caps[mic] for mic, row in grouped.items()):
                    continue
                rank = (sum(row["hits"] for row in grouped.values()), min(row["hits"] for row in grouped.values()),
                        -sum(row["false_triggers"] for row in grouped.values()))
                if best is None or rank > tuple(best["rank"]):
                    best = {"bundle": str(bundle), "rank": rank, "regularization": reg, "seed": seed,
                            "devices": grouped, "rule": {**rule, "score_network": network}}
        if best:
            results.append(best)
            print(bundle, best["rank"], best["devices"], flush=True)
            if chosen is None or tuple(best["rank"]) > tuple(chosen["rank"]):
                chosen = best
    if chosen is None:
        raise ValueError("No development candidate met both microphone limits")
    args.out.write_text(json.dumps({"hop_ms": 250, "input_ms": 1000, "noise_reduction": True,
                                    "standard_mel": args.standard_mel, "trigger": chosen["rule"],
                                    "selected": chosen, "caps": caps, "candidates": results},
                                   indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--audio", type=Path, required=True)
    prep.add_argument("--split", choices=SPLITS, required=True)
    prep.add_argument("--meeting", action="append", help="prepare the requested session only")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--standard-mel", action="store_true")
    prep.add_argument("--raw-logmel", action="store_true", help="omit per-band noise normalization for the original model")
    prep.set_defaults(run=prepare)
    extra = commands.add_parser("training-windows")
    extra.add_argument("--cache", type=Path, required=True)
    extra.add_argument("--bundle", type=Path, required=True)
    extra.add_argument("--out", type=Path, required=True)
    extra.set_defaults(run=augment)
    check = commands.add_parser("evaluate")
    check.add_argument("--cache", type=Path, required=True)
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--profile", type=Path, required=True)
    check.add_argument("--split", choices=("development", "test"), required=True)
    check.add_argument("--meeting", action="append", help="evaluate the requested session only")
    check.add_argument("--capture", type=Path)
    check.add_argument("--out", type=Path, required=True)
    check.set_defaults(run=evaluate)
    search = commands.add_parser("tune-trigger")
    search.add_argument("--cache", type=Path, required=True)
    search.add_argument("--bundle", type=Path, required=True)
    search.add_argument("--profile", type=Path, required=True)
    search.add_argument("--baseline", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True)
    search.set_defaults(run=tune)
    board = commands.add_parser("score-board", help="match a complete board capture to AMI word times")
    board.add_argument("--annotations", type=Path, required=True)
    board.add_argument("--wav", type=Path, required=True, help="original AMI meeting.microphone.wav")
    board.add_argument("--capture", type=Path, required=True)
    board.add_argument("--out", type=Path, required=True)
    board.set_defaults(run=score_board)
    train = commands.add_parser("fit")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--bundles", type=Path, nargs="+", required=True)
    train.add_argument("--baseline", type=Path, required=True)
    train.add_argument("--standard-mel", action="store_true")
    train.add_argument("--out", type=Path, required=True)
    train.set_defaults(run=fit)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
