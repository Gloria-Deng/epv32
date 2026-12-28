"""Measure and train a three-phase keyword branch on full AMI recordings."""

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
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from kws_conversation import MICS, by_device, meeting_index, score_recording
from kws_data import FRAME_HOP, FRAME_LEN, SAMPLE_RATE, TARGET_CLASS, StreamingLogMel
from kws_model import forward_int8
from kws_stream import pcm_windows
from kws_temporal import (PHASE_CENTRES, PHASE_TAPS, SCORE_SHIFT, adjust_temporal_yes,
                          apply_temporal_yes, phase_input, temporal_score)
from select_kws_events import trigger_times
from train_kws import load_quant_bundle
from train_kws_aligned import ADDITIONAL_PREVIOUS, FRESH
from train_kws_temporal import GROUPS, margins, words_for, write_data
from train_kws_trigger import design, events_at, network_score


SPLITS = {
    "train": GROUPS["train"] + ("TS3010d", "ES2013d", "IB4004"),
    "development": GROUPS["development"] + ("TS3004d", "ES2014d"),
    "diagnosis": GROUPS["previous"][:3],
    "test": ("TS3007d", "TS3012b", "ES2006d"),
    "suffix_test": ("ES2016d", "IS1006d"),
}
SEEDS = (20261251, 20261252)
CENTRE_MS = (np.asarray(PHASE_CENTRES) * FRAME_HOP + FRAME_LEN // 2) * 1000 / SAMPLE_RATE - 1000


def recordings(notes):
    with ZipFile(notes) as archive:
        index = meeting_index(archive)
        def people(names):
            return {person.attrib["global_name"] for name in names for person in index[name]}
        prior = people(set().union(*GROUPS.values(), FRESH, ADDITIONAL_PREVIOUS))
        used = set()
        metadata = {}
        for split, names in SPLITS.items():
            speakers = people(names)
            if speakers & used or (split.endswith("test") and speakers & prior):
                raise ValueError(f"{split} contains a shared speaker")
            used.update(speakers)
            metadata[split] = []
            for name in names:
                targets, near = words_for(archive, index, name)
                metadata[split].append(dict(meeting=name, speakers=sorted(people((name,))),
                                            targets=targets, near=near))
    return metadata


def takes(rows):
    for row in rows:
        microphones = ("Array1-01",) if row["meeting"] == "IB4004" else MICS
        for microphone in microphones:
            yield row, microphone


def prepare(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    metadata = recordings(args.annotations)
    write_data(args.cache / "meetings.json", metadata)
    base, _, _ = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    for split in args.split:
        for row, mic in takes(metadata[split]):
            key = f"{row['meeting']}.{mic}"
            output = args.cache / f"{key}.npz"
            if output.exists():
                continue
            wav = next((path / f"{key}.wav" for path in args.audio if (path / f"{key}.wav").is_file()), None)
            if wav is None:
                raise FileNotFoundError(f"{key}.wav")
            extract = StreamingLogMel(SAMPLE_RATE // 4, noise_reduction=profile.get("noise_reduction", False),
                                      standard_mel=profile.get("standard_mel", False))
            when, features, early, late, speech = [], [], [], [], []
            def infer():
                output, layers = forward_int8(np.stack(features), base)
                speech.append(output)
                early.append(layers["pw1"])
                late.append(layers["pw2"])
                features.clear()
            for end, pcm in pcm_windows(wav):
                when.append(end * 1000 // SAMPLE_RATE)
                features.append(extract.features(end, pcm))
                if len(features) == 192:
                    infer()
            if features:
                infer()
            np.savez(output, ends=when, scores=np.concatenate(speech),
                     early=np.concatenate(early), late=np.concatenate(late))
            print(key, len(when), flush=True)


def parts(cache, split):
    meta = json.loads((cache / "meetings.json").read_text(encoding="utf-8"))
    for row, mic in takes(meta[split]):
        with np.load(cache / f"{row['meeting']}.{mic}.npz") as data:
            yield {**row, "microphone": mic}, *(data[k] for k in ("ends", "scores", "early", "late"))


def current_score(logits, profile):
    network = profile["trigger"]["score_network"]
    params = [np.asarray(network[key], dtype=np.int32) for key in
              ("weights", "bias", "output", "output_bias")]
    return network_score(design(logits, network["history"]), *params)


def labels_for(row, ends):
    positive = np.zeros((len(ends), len(CENTRE_MS)), dtype=bool)
    excluded = np.zeros(len(ends), dtype=bool)
    confusable = np.zeros(len(ends), dtype=bool)
    for word in row["targets"]:
        start, end = word["start_ms"], word["end_ms"]
        first, last = ends.searchsorted([start + 100, end + 501])
        distance = np.abs(ends[first:last, None] + CENTRE_MS - (start + end) / 2)
        positive[first:last] |= distance <= 115
        excluded[slice(*ends.searchsorted([start - 200, end + 901]))] = True
    for start, end, _ in row["near"]:
        confusable[slice(*ends.searchsorted([start + 80, end + 420]))] = True
    return positive, ~excluded, confusable


def training(args, profile):
    features, class_scores, where, counts = [], [], [], []
    rng = np.random.default_rng(120451)
    for row, ends, logits, early, _ in parts(args.cache, "train"):
        positive, negative, similar = labels_for(row, ends)
        pos = np.flatnonzero(positive.any(axis=1))
        neg = np.flatnonzero(negative)
        hard = neg[np.argsort(current_score(logits, profile)[neg])[-1800:]]
        direct = neg[np.argsort(margins(logits)[neg])[-900:]]
        confusable = np.flatnonzero(similar & negative)
        common = rng.choice(neg, min(950, len(neg)), replace=False)
        chosen = np.unique(np.concatenate((pos, hard, direct, confusable, common)))
        features.append(phase_input(early[chosen]).astype(np.int8))
        class_scores.append(logits[chosen])
        where.append(positive[chosen])
        counts.append(dict(meeting=row["meeting"], microphone=row["microphone"], positives=len(pos),
                           negatives=len(chosen) - len(pos), near_words=len(confusable)))
    return tuple(map(np.concatenate, (features, class_scores, where))), counts


def train(data, seed):
    import torch
    from torch import nn
    from torch.nn.functional import softplus
    torch.set_num_threads(5)
    torch.manual_seed(seed)
    filters = 8
    templates = nn.Linear(48, filters)
    local = nn.Linear(filters, 1)
    global_score = nn.Linear(filters * 2 + 12, 1)
    optim = torch.optim.AdamW([*templates.parameters(), *local.parameters(), *global_score.parameters()],
                              lr=0.003, weight_decay=0.008)
    vectors = torch.from_numpy(data[0]).float() / 64
    scores = torch.from_numpy(data[1]).float() / 32
    mask = torch.from_numpy(data[2])
    pos, neg = torch.where(mask.any(1))[0], torch.where(~mask.any(1))[0]
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(12):
        losses = []
        for batch in neg[torch.randperm(len(neg), generator=gen)].split(192):
            p = pos[torch.randint(len(pos), (48,), generator=gen)]
            ids = torch.cat((p, batch))
            feats = templates(vectors[ids]).relu()
            pools = feats.reshape(-1, 2, feats.shape[1] // 2, filters).amax(2).flatten(1)
            decision = global_score(torch.cat((pools, scores[ids]), dim=1)).flatten()
            localized = local(feats).squeeze(2)
            true_positions = localized[:len(p)].masked_fill(~mask[p], -1e4).amax(1)
            background = localized[len(p):].amax(1)
            reversed_frames = vectors[p].reshape(len(p), -1, 3, 16).flip((1, 2)).flatten(2)
            reverse = local(templates(reversed_frames).relu()).squeeze(2).amax(1)
            loss = (softplus(-decision[:len(p)]).mean() + softplus(decision[len(p):]).mean()
                    + 0.45 * (softplus(-true_positions).mean() + softplus(background).mean())
                    + 0.10 * softplus(reverse).mean())
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        if epoch in (0, 5, 11):
            print(seed, epoch + 1, np.mean(losses), flush=True)
    weight = templates.weight.detach().numpy()
    step = np.abs(weight).max() / (127 * 64)
    w = np.rint(weight / (step * 64)).astype(np.int32).reshape(filters, 3, 16)
    bias = np.rint(templates.bias.detach().numpy() / step).astype(np.int32)
    peak = int(np.quantile(data[0] @ w.reshape(filters, 48).T + bias, 0.999))
    shift = max(0, peak.bit_length() - 7)
    output_unit = 16 * (1 << SCORE_SHIFT)
    input_units = np.r_[[step * (1 << shift)] * (2 * filters), [1 / 32] * 12]
    readout = np.rint(global_score.weight.detach().numpy().ravel() * input_units * output_unit).astype(np.int32)
    return dict(phase_taps=list(PHASE_TAPS), weights=w, bias=bias, pool_shift=shift, readout=readout,
                offset=round(float(global_score.bias.detach()[0]) * output_unit))


def summaries(rows, rule, base=False):
    events = trigger_times if base else events_at
    details = [score_recording(row, ends, events(ends, score, rule)) for row, ends, score in rows]
    return {"devices": by_device(details), "recordings": details}


def score_parts(records, branch):
    return [(row, ends, margins(apply_temporal_yes(scores, early, branch, TARGET_CLASS)))
            for row, ends, scores, early, _ in records]


def tune(rows, caps):
    scores = np.concatenate([score for _, _, score in rows])
    thresholds = range(int(np.percentile(scores, 93)), int(scores.max()) + 2)
    best = None
    for cut, gap, span in product(thresholds, (0, 4, 8, 12, 16), (2, 3)):
        trigger = dict(weak_margin=cut - gap, strong_margin=cut, confirm_windows=2,
                       rearm_windows=1, holdoff_windows=3)
        if span == 3:
            trigger["confirmation_span"] = 3
        stats = summaries(rows, trigger)["devices"]
        if any(stats[mic]["false_triggers"] > caps[mic] for mic in MICS):
            continue
        hits = [stats[mic]["hits"] for mic in MICS]
        rank = sum(hits), min(hits), -sum(stats[mic]["false_triggers"] for mic in MICS)
        if best is None or rank > best[0]:
            best = rank, trigger
    return best[1]


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    data, counts = training(args, profile)
    write_data(args.out / "training.json", counts)
    dev = list(parts(args.cache, "development"))
    baseline = summaries([(row, ends, scores) for row, ends, scores, _, _ in dev], profile["trigger"], base=True)
    write_data(args.out / "development_current.json", baseline)
    caps = (dict(zip(MICS, args.false_limits, strict=True)) if args.false_limits else
            {mic: values["false_triggers"] for mic, values in baseline["devices"].items()})
    print("Training", len(data[0]), int(data[2].any(axis=1).sum()), "caps", caps, flush=True)
    for seed in SEEDS:
        branch = train(data, seed)
        rows = score_parts(dev, branch)
        trigger = tune(rows, caps)
        result = summaries(rows, trigger)
        output = args.out / str(seed)
        output.mkdir(exist_ok=True)
        for name in ("quant.json", "quantized.npz", "model.pt"):
            copy2(args.bundle / name, output)
        write_data(output / "temporal_yes.json",
                   {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in branch.items()})
        write_data(output / "trigger_profile.json", {**profile, "trigger": trigger})
        write_data(output / "development.json", result)
        print(seed, result["devices"], trigger, flush=True)


def residual_features(records, branch, profile):
    network = profile["trigger"]["score_network"]
    history = network["history"]
    weights = np.asarray(network["weights"], dtype=np.int32)
    grouped_weights = weights.reshape(history, 14, -1)
    contribution = grouped_weights[:, [TARGET_CLASS, 12, 13]].sum(axis=1)
    hidden_bias = np.asarray(network["bias"], dtype=np.int32)
    output = np.asarray(network["output"], dtype=np.int32)
    for row, ends, scores, early, _ in records:
        hidden = design(scores, history) @ weights + hidden_bias
        correction = temporal_score(scores, early, branch)
        yield row, ends, scores, hidden, correction, contribution, output, network["output_bias"]


def residual_rows(features, choice):
    for row, ends, scores, hidden, correction, contribution, output, bias in features:
        adjusted = adjust_temporal_yes(scores, correction, choice, TARGET_CLASS)
        change = adjusted[:, TARGET_CLASS].astype(np.int32) - scores[:, TARGET_CLASS]
        history = len(contribution)
        earlier = np.pad(change, (history - 1, 0), mode="edge")
        blocks = np.lib.stride_tricks.sliding_window_view(earlier, history)
        counter = (np.maximum((hidden + blocks @ contribution) // 64, 0) @ output + bias) // 64
        yield row, ends, counter


def fit_residual(args):
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    development = list(parts(args.cache, "development"))
    baseline = summaries([(row, ends, scores) for row, ends, scores, *_ in development],
                         profile["trigger"], base=True)
    caps = (dict(zip(MICS, args.false_limits, strict=True)) if args.false_limits else
            {mic: values["false_triggers"] for mic, values in baseline["devices"].items()})
    for seed in SEEDS:
        source = args.out / str(seed)
        bundle, _, _ = load_quant_bundle(source)
        branch = bundle["temporal_yes"]
        features = list(residual_features(development, branch, profile))
        maximum = None
        for shift, centre in product((1, 2, 3, 4, 5), (-24, -8, 8, 24)):
            choice = dict(residual_shift=shift, residual_centre=centre)
            phased = list(residual_rows(features, choice))
            if shift == 1 and centre == -24:
                _, ends, scores, early, _ = development[0]
                altered = apply_temporal_yes(scores, early, {**branch, **choice}, TARGET_CLASS)
                exact = current_score(altered, profile)
                if not np.array_equal(exact, phased[0][2]):
                    raise RuntimeError("Residual trigger calculation differs")
            trigger = tune(phased, caps)
            result = summaries(phased, trigger)
            stats = result["devices"]
            hits = [stats[mic]["hits"] for mic in MICS]
            rank = (sum(hits), min(hits), -sum(stats[mic]["false_triggers"] for mic in MICS), shift)
            if maximum is None or rank > maximum[0]:
                maximum = rank, choice, trigger, result
        _, choice, trigger, result = maximum
        dest = args.out / f"{seed}_residual"
        dest.mkdir(exist_ok=True)
        for name in ("quant.json", "quantized.npz", "model.pt"):
            copy2(source / name, dest)
        write_data(dest / "temporal_yes.json", {k: v.tolist() if isinstance(v, np.ndarray) else v
                                               for k, v in {**branch, **choice}.items()})
        trigger["score_network"] = profile["trigger"]["score_network"]
        write_data(dest / "trigger_profile.json", {**profile, "trigger": trigger})
        write_data(dest / "development.json", result)
        print(seed, choice, result["devices"], flush=True)


def evaluate(args):
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    takes = list(parts(args.cache, "test"))
    baseline = summaries([(r, e, s) for r, e, s, _, _ in takes], profile["trigger"], base=True)
    write_data(args.out / "test_current.json", baseline)
    print("current", baseline["devices"], flush=True)
    for pick in (str(seed) + ending for seed in SEEDS for ending in ("", "_residual")):
        folder = args.out / pick
        if not folder.is_dir():
            continue
        weights, _, _ = load_quant_bundle(folder)
        profile = json.loads((folder / "trigger_profile.json").read_text())
        branch = weights["temporal_yes"]
        if "residual_shift" in branch:
            altered = [(row, ends, apply_temporal_yes(scores, early, branch, TARGET_CLASS))
                       for row, ends, scores, early, _ in takes]
            result = summaries(altered, profile["trigger"], base=True)
        else:
            result = summaries(score_parts(takes, branch), profile["trigger"])
        write_data(folder / "test.json", result)
        print(pick, result["devices"], flush=True)


def spoken_words(annotation_file, meeting_names):
    result = {}
    with ZipFile(annotation_file) as archive:
        index = meeting_index(archive)
        for name in meeting_names:
            tokens = []
            for person in index[name]:
                agent = person.attrib["nxt_agent"]
                root = ElementTree.fromstring(archive.read(f"words/{name}.{agent}.words.xml"))
                for word in root:
                    text = word.text or ""
                    if word.tag == "w" and any(c.isalpha() for c in text) and "starttime" in word.attrib and "endtime" in word.attrib:
                        tokens.append((round(float(word.attrib["starttime"]) * 1000),
                                       round(float(word.attrib["endtime"]) * 1000), text.lower()))
            result[name] = sorted(tokens)
    return result


def diagnose(args):
    args.out.mkdir(parents=True, exist_ok=True)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())

    output = []
    context = spoken_words(args.annotations, SPLITS["diagnosis"]) if args.annotations else {}
    for row, ends, logits, early, late in parts(args.cache, "diagnosis"):
        if row["microphone"] != MICS[0]:
            continue
        target = logits.argmax(1) == TARGET_CLASS
        rank = current_score(logits, profile)
        fired = trigger_times(ends, logits, profile["trigger"])
        scored = score_recording(row, ends, fired)
        words = scored["words"]
        selected = []
        for i, word in enumerate(words):
            end = min(word["end_ms"] + 500, words[i + 1]["start_ms"] + 99 if i + 1 < len(words) else ends[-1])
            idx = np.flatnonzero((word["start_ms"] + 100 <= ends) & (ends <= end) & target)
            if len(idx):
                best = idx[np.argmax(rank[idx])]
                selected.append(("yes_hit" if word["trigger_ms"] is not None else "yes_missed", best, word))
        used = {word["trigger_ms"] for word in words}
        false = [np.searchsorted(ends, time) for time in fired if time not in used]
        for best in false:
            known = [w for start, end, w in row["near"] if ends[best] - 600 <= end <= ends[best]
                     and start <= ends[best]]
            selected.append(("false_event", best, {"near": " ".join(dict.fromkeys(known))}))
        for category, i, word in selected:
            record = dict(meeting=row["meeting"], category=category, window_end_ms=int(ends[i]),
                          word_start_ms=word.get("start_ms"), word_end_ms=word.get("end_ms"),
                          labelled_near=word.get("near", ""),
                          spoken_last_700ms=" ".join(text for start, end, text in context.get(row["meeting"], ())
                                                      if ends[i] - 700 < end and start < ends[i]),
                          trigger_score=int(rank[i]),
                          yes_margin=int(margins(logits[i:i + 1])[0]))
            for name, layer in (("early", early), ("late", late)):
                values = layer[i, 9:32].astype(np.int16)
                mean = values.mean(axis=1)
                motion = np.abs(np.diff(values, axis=0)).mean(axis=1)
                for phase, chunk in zip(("start", "middle", "end"), np.array_split(np.arange(len(motion)), 3)):
                    record[f"{name}_motion_{phase}"] = round(float(motion[chunk].mean()), 4)
                    record[f"{name}_level_{phase}"] = round(float(mean[chunk].mean()), 4)
            output.append(record)
    with (args.out / "prepool_cases.csv").open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, output[0])
        table.writeheader()
        table.writerows(output)
    print({name: sum(row["category"] == name for row in output)
           for name in ("yes_hit","yes_missed","false_event")}, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(required=True)
    for name, action in (("prepare", prepare), ("fit", fit), ("fit-residual", fit_residual), ("evaluate", evaluate), ("diagnose", diagnose)):
        sub = stages.add_parser(name)
        sub.add_argument("--bundle", required=True, type=Path)
        sub.add_argument("--cache", required=True, type=Path)
        sub.set_defaults(run=action)
        if name == "prepare":
            sub.add_argument("--annotations", type=Path, required=True)
            sub.add_argument("--audio", type=Path, nargs="+", required=True)
            sub.add_argument("--split", nargs="+", choices=SPLITS, required=True)

        else:
            sub.add_argument("--out", type=Path, required=True)
        if name in ("fit", "fit-residual"):
            sub.add_argument("--false-limits", nargs=2, type=int, metavar=("HEADSET", "ARRAY"))
        if name == "diagnose":
            sub.add_argument("--annotations", type=Path)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
