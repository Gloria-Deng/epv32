"""Train a bounded word-shape correction and evaluate it in held-out rooms."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from itertools import product
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from kws_conversation import meeting_index, score_recording
from kws_data import SAMPLE_RATE, TARGET_CLASS, open_pcm_wav, read_wav_pcm16
from kws_stream_eval import captured_windows, score_triggers
from kws_suffix import ENDING, GLIDE, apply_suffix, load_suffix, suffix_score, target_margin, timed_levels
from select_kws_events import predict, trigger_times, window_features
from train_kws_aligned import ADDITIONAL_PREVIOUS, FRESH
from train_kws_phases import SPLITS, current_score, labels_for, takes
from train_kws_suffix import export_bundle, train
from train_kws_temporal import GROUPS, words_for, write_data
from train_kws_trigger import design, events_at


EXTRA_DEV = ("ES2012d", "IS1003d", "TS3003d")
TEST = ("ES2008d", "ES2015d", "IN1016", "IS1007d", "TS3005d", "TS3006d")
ICSI_TEST = ("Bed009",)
ADDITIONAL_TEST = ("ES2005b", "IS1002c")
ICSI_ADDITIONAL_TEST = ("Bmr003",)
ROOMS = {"E": "Edinburgh", "I": "Idiap", "T": "TNO", "B": "ICSI Berkeley"}
SOURCES = {"train": SPLITS["train"], "development": SPLITS["development"] + EXTRA_DEV
           + SPLITS["test"] + SPLITS["suffix_test"], "test": TEST}
SEEDS = (20261271, 20261272)
LAYOUTS = (ENDING, GLIDE)


def room(wav):
    return ROOMS[wav.name[0]]


def ami_rows(notes):
    with ZipFile(notes) as archive:
        index = meeting_index(archive)

        def people(names):
            return {p.attrib["global_name"] for name in names for p in index[name]}

        old = set().union(*SPLITS.values(), *GROUPS.values(), FRESH, ADDITIONAL_PREVIOUS, EXTRA_DEV)
        if (people(TEST + ADDITIONAL_TEST) & people(old)
                or people(TEST) & people(ADDITIONAL_TEST)
                or people(SOURCES["train"]) & people(SOURCES["development"])):
            raise ValueError("Meeting groups share speakers")
        rows = {}
        for split, names in {**SOURCES, "additional-test": ADDITIONAL_TEST}.items():
            rows[split] = []
            for meeting in names:
                targets, near = words_for(archive, index, meeting)
                rows[split].append(dict(meeting=meeting, speakers=sorted(people((meeting,))),
                                        targets=targets, near=near))
        return rows


def icsi_rows(notes, sessions):
    with ZipFile(notes) as archive:
        for meeting in sessions:
            targets, participants = [], []
            for name in sorted(archive.namelist()):
                if not name.startswith(f"ICSI/Words/{meeting}.") or not name.endswith(".words.xml"):
                    continue
                channel = name.split(".")[1]
                segments = ElementTree.fromstring(archive.read(f"ICSI/Segments/{meeting}.{channel}.segs.xml"))
                speaker = next(seg.attrib["participant"] for seg in segments.iter("segment")
                               if seg.get("participant"))
                participants.append(speaker)
                words = ElementTree.fromstring(archive.read(name))
                for token in words.iter("w"):
                    if (token.text or "").casefold().strip() != "yes":
                        continue
                    start, end = (token.get(key, "") for key in ("starttime", "endtime"))
                    if start and end:
                        targets.append(dict(speaker=speaker, start_ms=round(float(start) * 1000),
                                            end_ms=round(float(end) * 1000)))
            yield dict(meeting=meeting, speakers=participants,
                       targets=sorted(targets, key=lambda token: token["start_ms"]), near=[])


def find_audio(directories, name):
    return next(path / name for path in directories if (path / name).is_file())


def meetings(args, split):
    groups = ami_rows(args.annotations)
    additional = split == "test" and args.additional_test
    if additional:
        rows = [(row, "Mix-Headset") for row in groups["additional-test"]]
    else:
        rows = list(takes(groups[split]))
    if split == "test" and args.icsi_annotations:
        sessions = ICSI_ADDITIONAL_TEST if additional else ICSI_TEST
        rows.extend((row, "Mix-Headset") for row in icsi_rows(args.icsi_annotations, sessions))
    for row, mic in rows:
        if row["meeting"] == "IS1007d" and mic == "Array1-01":
            mic = "Array2-02"
        wav = find_audio(args.audio, f"{row['meeting']}.{mic}.wav")
        yield {**row, "microphone": mic, "room": room(wav)}, wav


def command_rows(directories):
    for directory in directories:
        annotations = json.loads((directory / "continuous_manifest.json").read_text(encoding="utf-8"))
        yield annotations, directory / "continuous.wav", "command_" + directory.parent.name + "_" + directory.name


def cache_audio(args, wav, key):
    dest = args.cache / (key + ".npz")
    if not dest.exists():
        ends, features = window_features(wav, noise_reduction=True)
        scores = predict(args.bundle, features)
        samples = read_wav_pcm16(wav)
        values = {layout: timed_levels(samples, ends, layout) for layout in LAYOUTS}
        np.savez_compressed(dest, ends=ends, scores=scores, **values)
        print(key, len(ends), flush=True)
    return dest


def data(args, split):
    sound = [(row, wav, wav.stem) for row, wav in meetings(args, split)]
    directories = {"train": args.command_train, "development": args.command_dev, "test": args.command_test}[split]
    sound.extend(command_rows(directories))
    for row, wav, key in sound:
        with np.load(cache_audio(args, wav, key)) as item:
            yield row, item["ends"], item["scores"], {layout: item[layout] for layout in LAYOUTS}


def training_data(rows, layout, profile):
    rng = np.random.default_rng(241204)
    selected = []
    for row, ends, scores, auxiliary in rows:
        if "clips" in row:
            targets = [dict(start_ms=word["start_ms"], end_ms=word.get("end_ms", word["start_ms"] + 1000))
                       for word in row["clips"] if word["class"] == "yes"]
            row = {"targets": targets, "near": []}
        positive, negative, similar = labels_for(row, ends)
        candidates = np.flatnonzero(negative)
        similarity = current_score(scores, profile)[candidates]
        hard = candidates[np.argsort(similarity)[-1500:]]
        common = rng.choice(candidates, min(1000, len(candidates)), replace=False)
        used = np.unique(np.r_[np.flatnonzero(positive.any(1)), hard, common, np.flatnonzero(negative & similar)])
        selected.append((auxiliary[layout][used], positive[used]))
    return tuple(map(np.concatenate, zip(*selected)))


def intervals(row, ends):
    if "clips" in row:
        words = sorted((w for w in row["clips"] if w["class"] == "yes"), key=lambda w: w["start_ms"])
        starts = [w["start_ms"] + (100 if "end_ms" in w else 1) for w in words]
        stops = [w.get("end_ms", w["start_ms"] + 1000) + 500 for w in words]
        mixed = np.asarray([w["background"] == "mixed" for w in words])
        lo, hi = row.get("negative_start_ms", 0), row["negative_ms"]
    else:
        starts = [max(1000, w["start_ms"] + 100) for w in row["targets"]]
        stops = [min(int(ends[-1]), w["end_ms"] + 500) for w in row["targets"]]
        mixed, lo, hi = None, 1000, int(ends[-1])
    stop = np.asarray(stops)
    stop[:-1] = np.minimum(stop[:-1], np.asarray(starts[1:]) - 1)
    return np.asarray(starts), stop, mixed, lo, hi


def counts(events, spans):
    start, stop, mixed, lo, hi = spans
    events = np.asarray(events)
    matched = np.r_[events, np.inf][np.searchsorted(events, start)] <= stop
    hits = int(matched.sum())
    if mixed is None:
        return hits, len(events) - hits, 0, 0
    negative = np.count_nonzero((lo <= events) & (events <= hi))
    return hits, int(negative), len(events) - negative - hits, int((matched & mixed).sum())


def terms(rows, model, profile):
    network = profile["trigger"]["score_network"]
    history = network["history"]
    weights = np.asarray(network["weights"], dtype=np.int32)
    effect = weights.reshape(history, 14, -1)[:, [TARGET_CLASS, 12, 13]].sum(axis=1)
    output = np.asarray(network["output"], dtype=np.int32)
    bias = np.asarray(network["bias"], dtype=np.int32)
    for _, _, scores, aux in rows:
        local = suffix_score(aux[model["layout"]], np.asarray(model["weights"]), model["bias"], model["shift"])
        yes = scores[:, TARGET_CLASS].astype(np.int32)
        yield design(scores, history) @ weights + bias, local, yes, target_margin(scores), effect, output


def corrected(terms, model, profile):
    output_bias = profile["trigger"]["score_network"]["output_bias"]
    for hidden, local, yes, margin, effect, output in terms:
        adjustment = (local - model["residual_centre"]) >> model["residual_shift"]
        if "correction_range" in model:
            adjustment = np.clip(adjustment, *model["correction_range"])
        if "margin_range" in model:
            lo, hi = model["margin_range"]
            adjustment = np.where((margin >= lo) & (margin <= hi), adjustment, 0)
        change = np.clip(yes + adjustment, -128, 127) - yes
        history = len(effect)
        lookback = np.lib.stride_tricks.sliding_window_view(np.pad(change, (history - 1, 0), mode="edge"), history)
        yield (np.maximum((hidden + lookback @ effect) // 64, 0) @ output + output_bias) // 64


def settings():
    for strong, gap, holdoff, span in product(range(48, 113, 4), (0, 8, 16, 24), (3, 5), (2, 3)):
        rule = dict(weak_margin=strong-gap, strong_margin=strong, confirm_windows=2,
                    rearm_windows=1, holdoff_windows=holdoff)
        if span == 3:
            rule["confirmation_span"] = 3
        yield rule


def fit(args, profile):
    development = list(data(args, "development"))
    prior = profile["trigger"]
    spans = [intervals(row, ends) for row, ends, _, _ in development]
    base = np.array([counts(trigger_times(ends, score, prior), ranges)
                     for (_, ends, score, _), ranges in zip(development, spans, strict=True)])
    sites = [row.get("room", "") for row, *_ in development]
    room_masks = [np.array([site == name for site in sites]) for name in sorted(set(sites) - {""})]
    channels = [row.get("microphone", "").split("-")[0] for row, *_ in development]
    mic_masks = [np.array([mic == name for mic in channels]) for name in ("Mix", "Array1")]
    commands = np.flatnonzero(np.array(sites) == "")
    spoken = np.flatnonzero(np.array(sites) != "")
    base_room = np.array([base[mask].sum(axis=0) for mask in room_masks])
    base_mic = np.array([base[mask, 1].sum() for mask in mic_masks])
    print("development room current", base_room.tolist(), "command current", base[commands].tolist(), flush=True)
    all_models = []
    if not args.margin_search:
        source = [item for item in data(args, "train") if not args.meeting_training or "clips" not in item[0]]
        for layout in (GLIDE,) if args.meeting_training else LAYOUTS:
            examples = training_data(source, layout, profile)
            print(layout, len(examples[0]), int(examples[1].any(1).sum()), flush=True)
            for seed in SEEDS:
                fitted = train(examples, seed)
                all_models.append((seed, dict(**fitted, layout=layout)))
    for folder in args.older:
        archived = load_suffix(folder)
        label = folder.name.removeprefix("ending_").removeprefix("glide_").removeprefix("suffix_")
        all_models.append((label, {"layout": ENDING, **archived}))
    if args.margin_search:
        choices = ((-6, 6), (0, 8), (-8, 16), (0, 16)) if args.pool_meeting_errors else ((-6, 6), (0, 8))
        ranges = product((2, 3, 4), (-32, -16), choices,
                         ((-8, 4), (-4, 8), (0, 12), (-12, 16), (-6, 24), (-24, 4)))
    else:
        ranges = product((1, 2, 3, 4), (-32, -16, 0), ((-6, 6), (-4, 12), (0, 8), None), (None,))
    ranges = tuple(ranges)
    choices = []
    for seed, model in all_models:
        values = list(terms(development, model, profile))
        best = None
        eligible = 0
        for shift, centre, limits, margin in ranges:
            choice = {key: val for key, val in model.items() if key not in ("correction_range", "margin_range")}
            choice.update(residual_shift=shift, residual_centre=centre)
            if limits:
                choice["correction_range"] = limits
            if margin:
                choice["margin_range"] = margin
            adjusted = list(corrected(values, choice, profile))
            for rule in settings():
                row_counts = np.zeros_like(base)
                for idx in commands:
                    row_counts[idx] = counts(events_at(development[idx][1], adjusted[idx], rule), spans[idx])
                    if (row_counts[idx, (0, 3)] < base[idx, (0, 3)]).any() or (
                            row_counts[idx, 1:3] > base[idx, 1:3]).any():
                        break
                else:
                    for idx in spoken:
                        row_counts[idx] = counts(events_at(development[idx][1], adjusted[idx], rule), spans[idx])
                    by_room = np.array([row_counts[mask].sum(axis=0) for mask in room_masks])
                    by_mic = np.array([row_counts[mask, 1].sum() for mask in mic_masks])
                    if (by_mic > base_mic).any() or (
                            not args.pool_meeting_errors and (by_room[:, 1] > base_room[:, 1]).any()):
                        continue
                    eligible += 1
                    delta = by_room[:, 0] - base_room[:, 0]
                    rank = (int((delta > 0).sum()), -int((delta < 0).sum()), int(delta.sum()),
                            int(row_counts[commands, 3].sum()), -int(row_counts[:, 1].sum()))
                    if best is None or rank > best[0]:
                        best = rank, choice, rule, row_counts.tolist()
        if best is None:
            print(seed, model["layout"], "no qualifying settings", flush=True)
            continue
        rank, choice, rule, result = best
        label = f"{model['layout']}_{seed}"
        choice = {**choice, "weights": choice["weights"].tolist()}
        report = dict(label=label, rank=rank, results=result, settings_qualified=eligible)
        export_bundle(args.bundle, args.out / label, profile, choice, rule, report)
        folder = args.out / label
        active_profile = json.loads((folder / "trigger_profile.json").read_text())
        write_data(folder / "trigger_profile.json", {**active_profile, "suffix_layout": model["layout"]})
        choices.append(report)
        print(label, rank, eligible, flush=True)
    counts_by_file = [row.get("meeting", "command") + "." + row.get("microphone", "") for row, *_ in development]
    write_data(args.out / "selection.json", dict(files=counts_by_file, current=base.tolist(),
                                                 candidates=sorted(choices, key=lambda row: row["rank"], reverse=True)))


def evaluate(rows, base, folder):
    profile = json.loads((folder / "trigger_profile.json").read_text()) if folder else base
    model = load_suffix(folder) if folder else None
    results = []
    for row, ends, scores, aux in rows:
        if model is not None:
            scores = apply_suffix(scores, aux[model.get("layout", ENDING)], model)
        events = trigger_times(ends.tolist(), scores, profile["trigger"])
        results.append(score_triggers(row, events) if "clips" in row else
                       {**score_recording(row, ends, events), "room": row["room"]})
    return results


def score_board(args):
    for index, (row, wav) in enumerate(meetings(args, "test"), 1):
        if args.meeting and row["meeting"] not in args.meeting:
            continue
        source = args.capture if args.capture.is_file() else args.capture.with_name(
            f"{args.capture.stem}_{index}{args.capture.suffix}")
        capture = source.read_text(encoding="utf-8-sig")
        timed = captured_windows(capture)
        hop = int(re.search(r"^KWS_HOP_MS=(\d+)$", capture, re.M)[1])
        with open_pcm_wav(wav) as audio:
            rate = audio.getframerate()
            samples = (audio.getnframes() * SAMPLE_RATE + rate - 1) // rate
        ends = [int(t[1]) for t in timed]
        if ends != list(range(1000, samples * 1000 // SAMPLE_RATE + 1, hop)):
            raise ValueError(f"{source} does not cover {wav.name}")
        result = score_recording(row, np.asarray(ends), [int(t[1]) for t in timed if int(t[5])])
        write_data(args.out / (wav.stem + ".json"), {**result, "room": row["room"]})
        print(wav.stem, result["hits"], result["targets"], result["false_triggers"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate", "score-board"))
    for key in ("annotations", "icsi-annotations", "bundle", "out", "cache", "capture"):
        parser.add_argument("--" + key, type=Path)
    for key in ("audio", "older", "command-train", "command-dev", "command-test", "candidates"):
        parser.add_argument("--" + key, type=Path, nargs="+", default=[])
    parser.add_argument("--split", nargs="+", choices=SOURCES, default=["train", "development"])
    parser.add_argument("--meeting", nargs="+")
    parser.add_argument("--additional-test", action="store_true", help="use the separate headset recordings for the test split")
    parser.add_argument("--margin-search", action="store_true", help="retune exported weights only near the original class decision")
    parser.add_argument("--meeting-training", action="store_true", help="fit the glide branch on speech from meetings only")
    parser.add_argument("--pool-meeting-errors", action="store_true", help="compare meeting errors by microphone across rooms")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "score-board":
        score_board(args)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    if args.stage == "prepare":
        for split in args.split:
            for _ in data(args, split):
                pass
    elif args.stage == "fit":
        fit(args, profile)
    else:
        rows = list(data(args, "test"))
        for model in (None, *args.candidates):
            label = model.name if model else "current"
            write_data(args.out / (label + ".json"), evaluate(rows, profile, model))


if __name__ == "__main__":
    main()
