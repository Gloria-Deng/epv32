"""Train an integer short-motion yes branch using meeting-disjoint splits."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np

from kws_conversation import MICS, by_device, meeting_index, score_recording, window_labels
from kws_data import SAMPLE_RATE, TARGET_CLASS, StreamingLogMel
from kws_model import forward_int8
from kws_stream import pcm_windows
from kws_temporal import FILTERS, SCORE_SHIFT, apply_temporal_yes, motion, pool_motion
from select_kws_events import trigger_times
from train_kws import load_quant_bundle
from train_kws_trigger import events_at


GROUPS = {
    "train": ("IN1008", "EN2006a", "IS1008d", "TS3008d"),
    "development": ("EN2009b", "IN1001"),
    "previous": ("EN2001b", "EN2004a", "EN2002a", "IN1007"),
    "test": ("IS1009d", "TS3011b"),
}
NEAR_WORDS = frozenset(("yeah", "yeh", "yep", "yup", "yesterday", "guess", "less",
                       "gets", "guest", "test", "best", "desk", "press", "rest", "chess"))
SEEDS = (20261221, 20261222)


def write_data(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def words_for(archive, entries, meeting, near_words=NEAR_WORDS):
    by_person = {}
    for person in entries[meeting]:
        speaker = person.attrib["global_name"]
        agent = person.attrib["nxt_agent"]
        path = f"words/{meeting}.{agent}.words.xml"
        rows = ElementTree.fromstring(archive.read(path))
        by_person[speaker] = [(round(float(w.attrib["starttime"]) * 1000),
                               round(float(w.attrib["endtime"]) * 1000), (w.text or "").lower())
                              for w in rows if w.tag == "w" and "starttime" in w.attrib
                              and "endtime" in w.attrib and any(c.isalpha() for c in (w.text or ""))]
    targets, near = [], []
    for speaker, own in by_person.items():
        other = [(start, end) for name, rows in by_person.items() if name != speaker
                 for start, end, _ in rows]
        for index, (start, end, word) in enumerate(own):
            if word in near_words:
                near.append((start, end, word))
            if word != "yes":
                continue
            previous = own[index - 1] if index else None
            following = own[index + 1] if index + 1 < len(own) else None
            before = start - previous[1] if previous else None
            after = following[0] - end if following else None
            targets.append(dict(speaker=speaker, start_ms=start, end_ms=end, short=end - start <= 200,
                                joined=any(gap is not None and gap <= 120 for gap in (before, after)),
                                overlaps=any(other_start < end and other_end > start
                                             for other_start, other_end in other),
                                previous=previous[2] if previous else "", following=following[2] if following else "",
                                before_ms=before, after_ms=after))
    return sorted(targets, key=lambda row: row["start_ms"]), sorted(near)


def annotated_groups(path):
    result, used = {}, set()
    with ZipFile(path) as annotations:
        index = meeting_index(annotations)
        for split, names in GROUPS.items():
            speakers = {p.attrib["global_name"] for name in names for p in index[name]}
            if used & speakers:
                raise ValueError(f"Shared people in {split}: {sorted(used & speakers)}")
            used.update(speakers)
            result[split] = {"speakers": sorted(speakers), "meetings": {}}
            for name in names:
                targets, near = words_for(annotations, index, name)
                result[split]["meetings"][name] = {"targets": targets, "near": near}
    return result


def prepared(args):
    args.out.mkdir(parents=True, exist_ok=True)
    groups = annotated_groups(args.original / "ami_public_manual_1.6.2.zip")
    write_data(args.out / "recordings.json", groups)
    weights, _, _ = load_quant_bundle(args.bundle)
    for group in args.split:
        for meeting in GROUPS[group]:
            for mic in MICS:
                prepare_recording(args, meeting, mic, weights)


def prepare_recording(args, meeting, mic, weights):
    key = f"{meeting}.{mic}"
    dest = args.out / f"{key}.npz"
    if dest.is_file():
        return
    path = next(directory / f"{key}.wav" for directory in (args.audio, args.original, args.previous)
                if directory is not None and (directory / f"{key}.wav").is_file())
    extractor = StreamingLogMel(SAMPLE_RATE // 4, noise_reduction=True)
    ends, activations, logits, batch = [], [], [], []

    def infer():
        scores, layers = forward_int8(np.stack(batch), weights)
        logits.append(scores)
        activations.append(layers["pw2"][:, -18:].copy())
        batch.clear()

    for end, pcm in pcm_windows(path):
        ends.append(end * 1000 // SAMPLE_RATE)
        batch.append(extractor.features(end, pcm))
        if len(batch) == 128:
            infer()
    if batch:
        infer()
    np.savez(dest, ends=np.asarray(ends), activations=np.concatenate(activations),
             logits=np.concatenate(logits))
    print(f"{key} {len(ends)} windows", flush=True)


def records(cache, split, groups):
    for name, take in groups[split]["meetings"].items():
        for mic in MICS:
            with np.load(cache / f"{name}.{mic}.npz") as z:
                yield ({"meeting": name, "microphone": mic, "targets": take["targets"]},
                       z["ends"], z["activations"], z["logits"], take["near"])


def margins(scores):
    return scores[:, TARGET_CLASS].astype(np.int32) - np.max(np.delete(scores, TARGET_CLASS, axis=1), axis=1)


def training_windows(rows):
    rng = np.random.default_rng(53120)
    x, original, y = [], [], []
    breakdown = []
    for row, ends, activations, logits, near in rows:
        label = window_labels(ends, row["targets"])
        positive = np.flatnonzero(label == 1)
        negative = np.flatnonzero(label == 0)
        chosen_margin = margins(logits)
        difficult = negative[np.argsort(chosen_margin[negative])[-min(2200, len(negative)):]]
        words = np.zeros(len(label), dtype=bool)
        for start, stop, _ in near:
            words |= (start + 80 <= ends) & (ends <= stop + 450)
        lexical = np.flatnonzero(words & (label == 0))
        common = rng.choice(negative, min(2200, len(negative)), replace=False)
        selected = np.unique(np.concatenate((positive, difficult, lexical, common)))
        x.append(motion(activations[selected]))
        original.append(logits[selected])
        y.append(label[selected])
        breakdown.append({**{key: row[key] for key in ("meeting", "microphone")},
                          "positive": len(positive), "negative": len(selected) - len(positive),
                          "near_word_windows": len(lexical), "near_word_tokens": len(near),
                          "near_word_forms": sorted({word for _, _, word in near})})
    return np.concatenate(x), np.concatenate(original), np.concatenate(y), breakdown


def train_branch(x, scores, labels, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    temporal = nn.Conv1d(16, FILTERS, kernel_size=2)
    readout = nn.Linear(FILTERS * 2 + scores.shape[1], 1)
    optimizer = torch.optim.AdamW([*temporal.parameters(), *readout.parameters()], lr=0.004,
                                  weight_decay=0.002)
    fit_x = torch.from_numpy(x).transpose(1, 2).float() / 32
    fit_scores = torch.from_numpy(scores).float() / 32
    fit_y = torch.from_numpy(labels).float()
    scale = torch.tensor(1.5 * np.sqrt((len(labels) - labels.sum()) / labels.sum()), dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=scale)
    order = torch.Generator().manual_seed(seed)
    for _ in range(10):
        for idx in torch.randperm(len(fit_y), generator=order).split(256):
            pooled = temporal(fit_x[idx]).relu().reshape(-1, FILTERS, 2, 8).amax(dim=3)
            joined = torch.cat((pooled.transpose(1, 2).flatten(1), fit_scores[idx]), dim=1)
            loss = loss_function(readout(joined).squeeze(1), fit_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    float_weights = temporal.weight.detach().numpy().transpose(0, 2, 1)
    quant_scale = np.abs(float_weights).max() / 127 / 32
    weights = np.rint(float_weights / (quant_scale * 32)).astype(np.int32)
    bias = np.rint(temporal.bias.detach().numpy() / quant_scale).astype(np.int32)
    peak = int(np.quantile(pool_motion(x, weights, bias), 0.999))
    pool_shift = max(0, peak.bit_length() - 7)
    units = np.array([quant_scale * (1 << pool_shift)] * (2 * FILTERS) + [1 / 32] * scores.shape[1])
    factor = 16 * (1 << SCORE_SHIFT)
    weight = np.rint(readout.weight.detach().numpy()[0] * units * factor).astype(np.int32)
    return {"weights": weights, "bias": bias, "pool_shift": pool_shift, "readout": weight,
            "offset": round(float(readout.bias.detach()[0]) * factor)}


def grouped(rows, rule, branch=None):
    detail = []
    for row, ends, activations, logits, _ in rows:
        scores = logits if branch is None else apply_temporal_yes(logits, activations, branch, TARGET_CLASS)
        fired = trigger_times(ends, scores, rule)
        detail.append(score_recording(row, ends, fired))
    return {"devices": by_device(detail), "recordings": detail}


def tune(development, branch, caps):
    converted = [(row, ends, margins(apply_temporal_yes(logits, x, branch, TARGET_CLASS)))
                 for row, ends, x, logits, _ in development]
    combined = np.concatenate([gap for _, _, gap in converted])
    thresholds = range(int(np.percentile(combined, 95)), int(combined.max()) + 2)
    best = None
    for strong, gap, span, holdoff in product(thresholds, (0, 5, 10, 16), (2, 3), (2, 5)):
        rule = dict(weak_margin=strong - gap, strong_margin=strong, confirm_windows=2, rearm_windows=1,
                    holdoff_windows=holdoff)
        if span == 3:
            rule["confirmation_span"] = 3
        report = by_device([score_recording(row, ends, events_at(ends, score, rule))
                            for row, ends, score in converted])
        if any(report[mic]["false_triggers"] > caps[mic] for mic in MICS):
            continue
        hits = [report[mic]["hits"] for mic in MICS]
        rank = (sum(hits), min(hits), -sum(report[mic]["false_triggers"] for mic in MICS))
        if best is None or rank > best[0]:
            best = rank, rule, report
    return best


def fit(args):
    groups = json.loads((args.cache / "recordings.json").read_text(encoding="utf-8"))
    old = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    train = records(args.cache, "train", groups)
    development = list(records(args.cache, "development", groups))
    baseline = grouped(development, old["trigger"])
    caps = {mic: result["false_triggers"] for mic, result in baseline["devices"].items()}
    x, original, y, breakdown = training_windows(train)
    print("Training windows", len(y), "positives", int(y.sum()), "false trigger limits", caps, flush=True)
    results = {}
    args.out.mkdir(parents=True, exist_ok=True)
    write_data(args.out / "training_windows.json", breakdown)
    write_data(args.out / "development_current.json", baseline)
    for seed in SEEDS:
        branch = train_branch(x, original, y, seed)
        _, rule, _ = tune(development, branch, caps)
        directory = args.out / str(seed)
        directory.mkdir(exist_ok=True)
        for name in ("quant.json", "quantized.npz", "model.pt"):
            copy2(args.bundle / name, directory / name)
        write_data(directory / "temporal_yes.json", {key: value.tolist() if isinstance(value, np.ndarray) else value
                                                     for key, value in branch.items()})
        write_data(directory / "trigger_profile.json", {"hop_ms": 250, "input_ms": 1000, "noise_reduction": True,
                                                        "trigger": rule})
        verified = grouped(development, rule, branch)
        write_data(directory / "development.json", verified)
        results[str(seed)] = verified["devices"]
        print(seed, rule, verified["devices"], flush=True)
    write_data(args.out / "selection.json", {"caps": caps, "current": baseline["devices"], "candidates": results})


def evaluate(args):
    groups = json.loads((args.cache / "recordings.json").read_text(encoding="utf-8"))
    takes = list(records(args.cache, args.split, groups))
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    current = grouped(takes, profile["trigger"])
    write_data(args.out / f"{args.split}_current.json", current)
    print("current", current["devices"], flush=True)
    for seed in SEEDS:
        directory = args.out / str(seed)
        weights, _, _ = load_quant_bundle(directory)
        profile = json.loads((directory / "trigger_profile.json").read_text(encoding="utf-8"))
        report = grouped(takes, profile["trigger"], weights["temporal_yes"])
        write_data(directory / f"{args.split}.json", report)
        print(seed, report["devices"], flush=True)


def diagnose(args):
    groups = json.loads((args.cache / "recordings.json").read_text(encoding="utf-8"))
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    source = list(records(args.cache, "previous", groups))
    counts = []
    rows = []
    for row, ends, _, logits, _ in source:
        truth = score_recording(row, ends, trigger_times(ends, logits, profile["trigger"]))
        words = truth["words"]
        for index, word in enumerate(words):
            stop = word["end_ms"] + 500
            if index + 1 < len(words):
                stop = min(stop, words[index + 1]["start_ms"] + 99)
            nearby = (word["start_ms"] + 100 <= ends) & (ends <= stop)
            first = (logits[nearby].argmax(axis=1) == TARGET_CLASS)
            gap = margins(logits[nearby])
            rows.append({"meeting": row["meeting"], "microphone": row["microphone"], **word,
                         "duration_ms": word["end_ms"] - word["start_ms"], "windows": int(nearby.sum()),
                         "top1_windows": int(first.sum()), "best_margin": int(gap.max()) if len(gap) else None})
    with (args.out / "word_diagnosis.csv").open("w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    for mic in MICS:
        lost = [row for row in rows if row["meeting"] != "IN1007" and row["microphone"] == mic
                and row["top1_windows"] and row["trigger_ms"] is None]
        counts.append({"microphone": mic, "missed_after_top1": len(lost),
                       **{key: sum(row[key] for row in lost) for key in ("short", "joined", "overlaps")}})
    write_data(args.out / "word_summary.json", counts)
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    stage = tasks.add_parser("prepare")
    stage.add_argument("--audio", type=Path, required=True)
    stage.add_argument("--original", type=Path, required=True)
    stage.add_argument("--previous", type=Path)
    stage.add_argument("--split", choices=GROUPS, nargs="+", required=True)
    stage.set_defaults(run=prepared)
    for name, run in (("fit", fit), ("evaluate", evaluate), ("diagnose", diagnose)):
        stage = tasks.add_parser(name)
        stage.add_argument("--cache", type=Path, required=True)
        if name == "evaluate":
            stage.add_argument("--split", choices=("test", "previous"), required=True)
        stage.set_defaults(run=run)
    for stage in tasks.choices.values():
        stage.add_argument("--out", type=Path, required=True)
        stage.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
