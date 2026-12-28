"""Fit and compare an INT8 yes phone sequence on meeting recordings."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2"),
                str(REPORT.parent / "short_landmark_20261205")]

from inspect_ami_phones import labeled_words
from kws_conversation import meeting_index
from kws_data import FRAME_HOP, FRAME_LEN, SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_model import forward_int8
from kws_suffix import apply_suffix, load_suffix, timed_levels
from kws_temporal import PHONE_FIRST, PHONE_SPANS, adjust_temporal_yes, load_branch, phone_pool
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, feature_crops, groups, read_features, recordings, score_rows
from train_kws_crossroom import counts, intervals
from train_kws_frication import short_hits
from train_kws_phases import current_score
from train_kws_temporal import write_data
from train_kws_trigger import events_at

SOURCES = ("pw1", "pw2")
STATES = {"y": 0, "eh": 1, "s": 2}
FRAME_MS = (np.arange(32) * FRAME_HOP + FRAME_LEN / 2) * 1000 / SAMPLE_RATE - 1000
SAMPLES_PER_MS = SAMPLE_RATE // 1000


def select_tokens(manual, automatic, metadata, rng):
    index = meeting_index(manual)
    selected = {}
    for row in metadata["train"]:
        name = row["meeting"]
        if name not in index:
            continue
        tokens = [word for speaker in index[name]
                  for word in labeled_words(manual, automatic, name, speaker, include_spans=True)
                  if word["phone_spans"]]
        chosen = []
        for word in sorted({item["word"] for item in tokens}):
            items = [item for item in tokens if item["word"] == word]
            if word == "yeah" and len(items) > 100:
                items = [items[i] for i in rng.choice(len(items), 100, replace=False)]
            chosen.extend(items)
        selected[name] = chosen
    return selected


def training_examples(args, weights, metadata):
    rng = np.random.default_rng(20261341)
    sample = {layer: [] for layer in SOURCES}
    joint = {layer: [] for layer in SOURCES}
    word_alignments, word_frames = [], []
    labels = []
    statistics = []
    with ZipFile(args.ami) as manual, ZipFile(args.automatic) as automatic:
        tokens = select_tokens(manual, automatic, metadata, rng)
    for row, wav, name in recordings(args, "train", metadata):
        if row["meeting"] not in tokens:
            continue
        pcm = read_wav_pcm16(wav)
        starts, masks, sequence = [], [], []
        used = Counter()
        for word in tokens[row["meeting"]]:
            spans = word["phone_spans"]
            first, last = spans[0][1], spans[-1][2]
            if abs(first - word["start_ms"]) > 110 or abs(last - word["end_ms"]) > 110:
                continue
            positive = word["word"] == "yes"
            ends = last + np.array((45, 133, 221) if positive else (95, 193))
            ends = ends[(ends >= 1000) & (ends * SAMPLES_PER_MS <= len(pcm))]
            centres = ends[:, None] + FRAME_MS
            target = np.full(centres.shape, -1, dtype=np.int8)
            for phone, start, stop in spans:
                state = STATES.get(phone, 3)
                target[(centres >= start) & (centres < stop)] = state
            use = (target != -1).any(axis=1)
            if use.any():
                starts.extend(ends[use] * SAMPLES_PER_MS)
                masks.extend(target[use])
                if args.joint:
                    # Keep the same speaker's three annotated sounds in every positive sequence.
                    at = np.arange(PHONE_FIRST, len(FRAME_MS))
                    valid = np.stack([(target[:, at-onset] == 0) & (target[:, at-vowel] == 1)
                                      & (target[:, at] == 2) for onset, vowel in PHONE_SPANS], axis=1)
                    word_type = positive and word["matched_phones"] == "y eh s"
                    if word_type:
                        sequence.extend(np.where(valid.any(axis=(1, 2))[:, None, None], valid, -1)[use])
                    else:
                        overlaps = np.zeros(len(ends), dtype=bool)
                        for yes in row["targets"]:
                            overlaps |= (ends >= yes["start_ms"]) & (ends - 900 <= yes["end_ms"])
                        sequence.extend(np.where((overlaps | positive)[use, None, None], -1, 0)
                                        .astype(np.int8).repeat(2, axis=1).repeat(len(at), axis=2))
                used[word["word"]] += 1
        safe = rng.integers(1000, len(pcm) // SAMPLES_PER_MS, size=180)
        outside = np.ones(len(safe), dtype=bool)
        for word in row["targets"]:
            outside &= (safe < word["start_ms"] - 100) | (safe > word["end_ms"] + 1200)
        marks = np.full((outside.sum(), len(FRAME_MS)), -1, dtype=np.int8)
        marks[:, [12, 20, 27]] = 3
        starts.extend(safe[outside] * SAMPLES_PER_MS)
        masks.extend(marks)
        if args.joint:
            sequence.extend(np.zeros((len(marks), 2, len(FRAME_MS)-PHONE_FIRST), dtype=np.int8))
            word_alignments.append(np.asarray(sequence))
            word_frames.append(np.asarray(masks))
        masks = np.asarray(masks)
        acoustic = feature_crops(pcm, np.asarray(starts), "original")
        for i in range(0, len(acoustic), 320):
            _, layers = forward_int8(acoustic[i:i+320], weights)
            current = masks[i:i+320]
            for layer in SOURCES:
                sample[layer].append(layers[layer][current >= 0])
                if args.joint:
                    joint[layer].append(layers[layer])
            labels.append(current[current >= 0])
        statistics.append({"recording": name, "words": dict(used), "frames": int((masks >= 0).sum())})
        print(name, dict(used), flush=True)
    sequences = None
    if args.joint:
        sequences = ({layer: np.concatenate(chunks) for layer, chunks in joint.items()},
                     np.concatenate(word_frames), np.concatenate(word_alignments))
    return {layer: np.concatenate(values) for layer, values in sample.items()}, np.concatenate(labels), statistics, sequences


def fit_phone_model(features, labels, source, sequences=None):
    from sklearn.linear_model import LogisticRegression

    classifier = LogisticRegression(C=0.16, class_weight="balanced", max_iter=300)
    classifier.fit(features.astype(np.float32) / 32, labels)
    slope = classifier.coef_[:3] - classifier.coef_[3]
    intercept = classifier.intercept_[:3] - classifier.intercept_[3]
    if sequences is not None:
        layers, frames, aligned = sequences
        slope, intercept = fit_word_model(layers[source], frames, aligned, slope, intercept)
    frac = max(0, int(np.floor(np.log2(110 / np.abs(slope).max()))))
    factor = 1 << frac
    bias = np.rint((intercept + 7) * 32 * factor).astype(np.int32)
    weight = np.rint(slope * factor).astype(np.int32)
    return dict(phone_order=True, source=source, weights=weight, bias=bias,
                pool_shift=frac + 2, readout=np.array([256, 0] + [0] * 12),
                offset=0)


\
def fit_word_model(activation, frames, aligned, slope, intercept):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(4)
    sampler = torch.Generator().manual_seed(20261354)
    features = torch.from_numpy(activation)
    labels = torch.from_numpy(frames).long()
    align = torch.from_numpy(aligned > 0)
    positive = torch.from_numpy(np.flatnonzero((aligned > 0).any(axis=(1, 2))))
    negative = torch.from_numpy(np.flatnonzero((aligned == 0).all(axis=(1, 2))))
    take = torch.arange(PHONE_FIRST, len(FRAME_MS))
    weight = torch.nn.Parameter(torch.from_numpy(slope.astype(np.float32)))
    bias = torch.nn.Parameter(torch.from_numpy(intercept.astype(np.float32)))
    optimizer = torch.optim.AdamW((weight, bias), lr=0.018, weight_decay=0.007)
    print("Word-aligned windows", len(positive), "non-target windows", len(negative), flush=True)
    for epoch in range(22):
        total = []
        for non_target in negative[torch.randperm(len(negative), generator=sampler)].split(120):
            target = positive[torch.randint(len(positive), (48,), generator=sampler)]
            ids = torch.cat((target, non_target))
            state = F.linear(features[ids].float() / 32, weight, bias)
            words = torch.stack([torch.minimum(torch.minimum(state[:, take-onset, 0],
                state[:, take-vowel, 1]), state[:, take, 2]) for onset, vowel in PHONE_SPANS], dim=1)
            yes = words[:len(target)].masked_fill(~align[target], -100.0).amax(dim=(1, 2))
            other = words[len(target):].amax(dim=(1, 2))
            phone = F.pad(state, (0, 1)).reshape(-1, 4)
            label = labels[ids].reshape(-1)
            phone_loss = F.cross_entropy(phone, label, ignore_index=-1)
            loss = F.softplus(0.65 - yes).mean() + F.softplus(other + .45).mean() + .6 * phone_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total.append(float(loss.detach()))
        print(f"Joint epoch {epoch+1}: {np.mean(total):.5f}", flush=True)
    return weight.detach().numpy(), bias.detach().numpy()


def extract(args, split, metadata, weights, branches, suffix):
    for row, wav, name in recordings(args, split, metadata):
        ends, x = read_features(args, wav, name, "original")
        raw, cues = [], {layer: [] for layer in branches}
        for i in range(0, len(x), 320):
            logits, layers = forward_int8(x[i:i+320], weights)
            raw.append(logits)
            for variant, branch in branches.items():
                local = phone_pool(layers[branch["source"]], branch)[:, 0] >> branch["pool_shift"]
                cues[variant].append(local.clip(0, 127))
        logits = np.concatenate(raw)
        previous = args.previous_features / (name + ".npz")
        if previous.is_file():
            with np.load(previous) as saved:
                tail = saved["suffix"] if np.array_equal(ends, saved["ends"]) else None
        else:
            tail = None
        if tail is None:
            tail = timed_levels(read_wav_pcm16(wav), ends, suffix["layout"])
        print(split, name, len(ends), flush=True)
        yield row, ends, logits, tail, {layer: np.concatenate(values) for layer, values in cues.items()}


def evaluate(records, profile, suffix, candidate=None, name=None):
    scores = []
    for row, ends, original, tail, cues in records:
        if candidate:
            adjusted = adjust_temporal_yes(original, cues[name], candidate, TARGET_CLASS)
            logits = apply_suffix(adjusted, tail, suffix) if candidate["suffix"] else adjusted
        else:
            logits = original if suffix is None else apply_suffix(original, tail, suffix)
        scores.append((row, ends, logits))
    return score_rows(scores, profile)


def search(records, profile, suffix):
    spans = [intervals(row, ends) for row, ends, *_ in records]
    short = []
    for (row, *_), (first, last, *_) in zip(records, spans, strict=True):
        mask = np.asarray([w["end_ms"] - w["start_ms"] <= SHORT_MS for w in row.get("targets", ())], dtype=bool)
        if "targets" in row:
            short.append((first[mask], last[mask]))
        else:
            short.append((np.array([], dtype=int), np.array([], dtype=int)))
    room = np.asarray([row.get("room", "") for row, *_ in records])
    room_names = sorted(set(room) - {""})
    room_sum = np.array([room == name for name in room_names], dtype=np.int32)
    rule = profile["trigger"]

    def measure(model):
        events = []
        for row, ends, raw, aux, cues in records:
            logits = raw
            if model:
                logits = adjust_temporal_yes(raw, cues[model["source"]], model, TARGET_CLASS)
                if model["suffix"]:
                    logits = apply_suffix(logits, aux, suffix)
            else:
                logits = apply_suffix(raw, aux, suffix)
            events.append(events_at(ends, current_score(logits, profile), rule))
        return np.asarray([counts(times, regions) for times, regions in zip(events, spans, strict=True)]), short_hits(events, short)

    baseline, base_short = measure(None)
    best_each, results = {}, []
    for layer in SOURCES:
        local = np.concatenate([cues[layer] for *_, cues in records])
        centres = sorted(set(np.percentile(local, [63, 78, 90, 95, 99]).astype(int).tolist()))
        best = None
        for centre, shift, addition, uses_suffix in product(centres, (1, 2, 3), ((0, 18), (-6, 16)), (False, True)):
            candidate = {"source": layer, "residual_centre": centre, "residual_shift": shift,
                         "residual_range": addition, "suffix": uses_suffix}
            actual, short_count = measure(candidate)
            delta = actual - baseline
            by_room = room_sum @ delta
            commands = delta[room == ""]
            penalties = ((-commands[:, (0, 3)]).clip(0).sum()
                         + commands[:, 1].clip(0).sum() * 2 + commands[:, 2].clip(0).sum() * 5)
            losses = int(by_room[:, 1].clip(0).sum())
            rank = (-int(penalties), -losses, short_count-base_short, int(by_room[:, 0].sum()),
                    -int(by_room[:, 1].sum()), int(commands[:, 0].sum()))
            summary = dict(candidate, rank=rank, rooms={name: v[:2].tolist() for name, v in
                           zip(room_names, by_room, strict=True)}, commands=commands.tolist())
            results.append(summary)
            if best is None or rank > best["rank"]:
                best = summary
                print("development", summary, flush=True)
        best_each[layer] = best
    return best_each, results


def export(args, branches, best):
    for layer, params in best.items():
        dest = args.out / layer
        dest.mkdir(exist_ok=True)
        for name in ("quantized.npz", "quant.json", "trigger_profile.json"):
            copyfile(args.bundle / name, dest / name)
        branch = dict(branches[layer], **{key: params[key] for key in (
            "residual_centre", "residual_shift", "residual_range", "suffix")})
        if branch["suffix"]:
            copyfile(args.suffix / "suffix_model.json", dest / "suffix_model.json")
            copyfile(args.suffix / "trigger_profile.json", dest / "trigger_profile.json")
        stored = {key: val.tolist() if isinstance(val, np.ndarray) else val for key, val in branch.items()}
        write_data(dest / "temporal_yes.json", stored)
        write_data(dest / "selection.json", params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "calibrate", "evaluate"))
    for name in ("ami", "automatic", "icsi", "meeting-plan", "cache", "previous-features",
                 "bundle", "suffix", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("audio", "command-train", "command-dev", "command-test"):
        parser.add_argument("--" + name, type=Path, nargs="+", default=[])
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--joint-candidates", type=Path)
    parser.add_argument("--published-suffix", type=Path)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    weights, _, _ = load_quant_bundle(args.bundle)
    suffix = load_suffix(args.suffix)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    metadata = groups(args)
    if args.stage == "fit":
        feature, labels, statistics, sequences = training_examples(args, weights, metadata)
        write_data(args.out / "training.json", statistics)
        branches = {source: fit_phone_model(feature[source], labels, source, sequences) for source in SOURCES}
    else:
        branches = {source: load_branch(args.candidates / source) for source in SOURCES}
    if args.stage in ("fit", "calibrate"):
        development = list(extract(args, "development", metadata, weights, branches, suffix))
        best, results = search(development, profile, suffix)
        export(args, branches, best)
        write_data(args.out / "development_choices.json", results)
    else:
        if args.joint_candidates:
            branches.update({source + "_joint": load_branch(args.joint_candidates / source) for source in SOURCES})
        test = list(extract(args, "test", metadata, weights, branches, suffix))
        write_data(args.out / "official.json", evaluate(test, profile, None))
        write_data(args.out / "frication.json", evaluate(test, profile, suffix))
        if args.published_suffix:
            write_data(args.out / "published.json", evaluate(test, profile, load_suffix(args.published_suffix)))
        for name, branch in branches.items():
            write_data(args.out / f"{name}.json", evaluate(test, profile, suffix, branch, name))


if __name__ == "__main__":
    main()

