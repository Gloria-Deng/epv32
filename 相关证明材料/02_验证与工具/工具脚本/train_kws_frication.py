"""Fit a frame-aligned frication branch with the original continuous trigger."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from kws_data import FRAME_HOP, FRAME_LEN, SAMPLE_RATE, read_wav_pcm16, round_half_away
from kws_suffix import FRICATION, FRICATION_FAST, LANDMARK, apply_suffix, load_suffix, positions, timed_levels
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, groups, integer_logits, read_features, recordings, score_rows
from train_kws_crossroom import corrected, counts, intervals, terms
from train_kws_phases import current_score
from train_kws_temporal import write_data
from train_kws_trigger import events_at


RIVAL_WORDS = frozenset(("yeah", "yeh", "yep", "yup", "guess", "less", "test", "best",
                         "press", "rest", "gets", "guest", "chess", "desk"))


def read_recording(args, reference, row, wav, name):
    dest = args.suffix_cache / (name + ".npz")
    if not dest.exists():
        prior = args.original_cache / (name + ".npz") if args.original_cache else None
        if prior and prior.is_file():
            with np.load(prior) as from_cache:
                ends, original = from_cache["ends"], from_cache["original"]
        else:
            ends, x = read_features(args, wav, name, "original")
            original = integer_logits(x, reference)
        pcm = read_wav_pcm16(wav)
        suffix = timed_levels(pcm, ends, args.layout)
        np.savez_compressed(dest, ends=ends, original=original, suffix=suffix)
        print(name, len(ends), flush=True)
    with np.load(dest) as saved:
        return row, wav, saved["ends"], saved["original"], saved["suffix"]


def corpus(args, split, reference):
    inputs = list(recordings(args, split, groups(args)))
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        return list(pool.map(lambda data: read_recording(args, reference, *data), inputs))


def align_ending(ends, words, layout):
    if layout == LANDMARK:
        centres = positions(layout)[:, -2:].mean(axis=1)
    else:
        step = FRAME_HOP // 2 if layout == FRICATION_FAST else FRAME_HOP
        centres = positions(layout)[:, 4] + 2 * step
    phase_time = (centres + FRAME_LEN / 2) * 1000 / SAMPLE_RATE - 1000
    phase = ends[:, None] + phase_time
    allowed = np.zeros(phase.shape, dtype=bool)
    strength = np.zeros(len(ends), dtype=np.float32)
    safe = np.ones(len(ends), dtype=bool)
    for word in words:
        start, end = word["start_ms"], word["end_ms"]
        support = (ends >= max(start + 95, end - 55)) & (ends <= end + 450)
        first, last = (85, 25) if layout == LANDMARK else (160, 70)
        which = (phase[support] >= max(start + 60, end - first)) & (phase[support] <= end + last)
        allowed[support] |= which
        weight = 2.2 if end - start <= SHORT_MS else 1.0
        strength[support] = np.maximum(strength[support], weight * which.any(axis=1))
        safe[(ends >= start - 150) & (ends <= end + 820)] = False
    return allowed, strength, safe


def train_examples(data, profile, layout):
    rng = np.random.default_rng(120523)
    records, statistics = [], []
    for row, wav, ends, logits, tail in data:
        if "targets" not in row:
            continue
        alignment, strength, safe = align_ending(ends, row["targets"], layout)
        negative = np.flatnonzero(safe)
        activity = current_score(logits, profile)
        hard = negative[np.argsort(activity[negative])[-400:]]
        background = rng.choice(negative, min(400, len(negative)), replace=False)
        lexical = np.zeros(len(ends), dtype=bool)
        for start, end, word in row["near"]:
            if word in RIVAL_WORDS:
                lexical[(ends >= max(start + 75, end - 55)) & (ends <= end + 380)] = True
        hard_words = np.flatnonzero(safe & lexical)
        use = np.unique(np.r_[np.flatnonzero(strength), hard, background, hard_words])
        quality = np.where(strength[use] > 0, strength[use], 1 + .7 * lexical[use] + .55 * np.isin(use, hard))
        records.append((tail[use], alignment[use], quality))
        short = [word for word in row["targets"] if word["end_ms"]-word["start_ms"] <= SHORT_MS]
        offsets = np.array([45, 105, 165, 225, 310])
        added = 0
        if short:
            extra_ends = np.unique(np.concatenate([w["end_ms"] + offsets for w in short]))
            extra_ends = extra_ends[(extra_ends >= 1000) & (extra_ends <= ends[-1])]
            mask, strength_extra, _ = align_ending(extra_ends, short, layout)
            keep = strength_extra > 0
            if keep.any():
                extra = timed_levels(read_wav_pcm16(wav), extra_ends[keep], layout)
                records.append((extra, mask[keep], strength_extra[keep]))
                added = int(keep.sum())
        statistics.append(dict(meeting=row["meeting"], microphone=row["microphone"],
                               positives=int((strength[use] > 0).sum()), added_short_windows=added,
                               near_negatives=len(hard_words), windows=len(use)))
    return tuple(map(np.concatenate, zip(*records, strict=True))), statistics


def train(examples, banks, seed, epochs, threads, layout, initial_mode="standard"):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, where, strength = examples
    positive = where.any(axis=1)
    pos, neg = np.flatnonzero(positive), np.flatnonzero(~positive)
    initial = [[.05, .7, .0, .15], [.65, .10, .50, .0]] if banks == 2 else [[.50, .6, .35, .10]]
    initial_bias = [4., -6.] if banks == 2 else [0.]
    if initial_mode == "alternate":
        initial = rng.normal(0, .2, size=(banks, 4))
        initial_bias = [0.] * banks
    weight = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float32))
    bias = torch.nn.Parameter(torch.tensor(initial_bias))
    mask = torch.tensor([[0., 1., 0., 1.], [1., 0., 1., 0.]]) if banks == 2 else torch.ones_like(weight)
    optimizer = torch.optim.AdamW([weight, bias], lr=.025, weight_decay=.002)
    for epoch in range(epochs):
        order = rng.permutation(neg)
        losses = []
        for j in range(0, len(order), 256):
            idx = np.r_[rng.choice(pos, 112), order[j:j+256]]
            samples = torch.from_numpy(x[idx]).float()
            align = torch.from_numpy(where[idx])
            is_yes = align.any(dim=1)
            fixed_w = (weight * 16).round().clamp(-127, 127)
            exact_w = (weight * 16 + (fixed_w-weight*16).detach()) * mask
            fixed_b = (bias * 16).round()
            exact_b = bias * 16 + (fixed_b - bias * 16).detach()
            responses = F.linear(samples, exact_w, exact_b).amin(dim=-1)
            peak = responses.amax(dim=1)
            target = responses[is_yes].masked_fill(~align[is_yes], -1e6).amax(dim=1)
            pos_loss = F.softplus(-target/112 + 0.35) + .12 * F.relu((peak[is_yes]-target)/112)
            neg_loss = F.softplus(peak[~is_yes]/112 + 0.35)
            importance = torch.from_numpy(strength[idx]).float()
            loss = (pos_loss*importance[is_yes]).mean() + (neg_loss*importance[~is_yes]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"{banks} filter(s), epoch {epoch+1}: {float(np.mean(losses)):.4f}", flush=True)
    weights = np.clip(round_half_away((weight*mask).detach().numpy()*16), -127, 127).astype(np.int32)
    biases = round_half_away(bias.detach().numpy()*16).astype(np.int32)
    if banks == 1:
        weights, biases = weights[0], biases[0]
    return dict(weights=weights.tolist(), bias=biases.tolist(), layout=layout, shift=4)


def model_rows(data, layout):
    return [(row, ends, original, {layout: aux}) for row, _, ends, original, aux in data]


def report(data, profile, model=None):
    logits = ((row, ends, original if model is None else apply_suffix(original, aux, model))
              for row, _, ends, original, aux in data)
    return score_rows(logits, profile)


def candidate_counts(rows, event_scores, profile, spans):
    rule = profile["trigger"]
    events = [events_at(ends.tolist(), score, rule) for (_, ends, _, _), score in zip(rows, event_scores, strict=True)]
    return np.asarray([counts(fired, limits) for fired, limits in zip(events, spans, strict=True)]), events


def short_hits(events, short_spans):
    return int(sum(np.count_nonzero(np.r_[fired, np.inf][np.searchsorted(fired, first)] <= last)
                   for fired, (first, last) in zip(events, short_spans, strict=True)))


def export_choice(bundle, base_bundle, model, choice, data, profile):
    bundle.mkdir(exist_ok=True)
    for name in ("quantized.npz", "quant.json"):
        copyfile(base_bundle / name, bundle / name)
    write_data(bundle / "trigger_profile.json", {**profile, "spectral_suffix": True, "suffix_layout": model["layout"]})
    write_data(bundle / "suffix_model.json", model)
    write_data(bundle / "selection.json", choice)
    write_data(bundle / "development.json", report(data, profile, load_suffix(bundle)))


def select(data, profile, trained, out, base_bundle):
    rows = model_rows(data, trained["layout"])
    spans = [intervals(row, ends) for row, ends, *_ in rows]
    short_spans = []
    for (row, *_), (first, last, *_) in zip(rows, spans, strict=True):
        if "targets" not in row:
            short_spans.append((np.array([], dtype=int), np.array([], dtype=int)))
            continue
        short = np.array([w["end_ms"] - w["start_ms"] <= SHORT_MS for w in row["targets"]], dtype=bool)
        short_spans.append((first[short], last[short]))
    base, baseline_events = candidate_counts(rows, (current_score(scores, profile) for _, _, scores, _ in rows),
                                             profile, spans)
    short_base = short_hits(baseline_events, short_spans)
    rooms = np.array([row.get("room", "") for row, *_ in rows])
    room_names = sorted(map(str, set(rooms) - {""}))
    commands = rooms == ""
    delta_mask = np.stack([rooms == room for room in room_names])
    fixed = list(terms(rows, trained, profile))
    local = np.concatenate([row[1] for row in fixed])
    centres = sorted(set(np.percentile(local, [55, 70, 82, 90, 95, 98, 99.5]).astype(int).tolist()))
    trial, best, short_choice = [], None, None
    margin_ranges = ((-24, 16), (-12, 20), (-6, 16), (0, 18))
    corrections = ((0, 18), (-8, 14), (-12, 20), (-10, 0))
    if trained["layout"] == LANDMARK:
        margin_ranges = ((-40, 20), (-24, 16), (-12, 20), (-6, 16))
        corrections = ((0, 22), (-8, 18), (-12, 26), (-10, 0))
    for centre, shift, margins, correction in product(centres, (0, 1, 2), margin_ranges, corrections):
        model = dict(**trained, residual_centre=centre, residual_shift=shift,
                     margin_range=margins, correction_range=correction)
        measured, events = candidate_counts(rows, corrected(fixed, model, profile), profile, spans)
        delta = measured - base
        command = delta[commands]
        room = delta_mask.astype(int) @ delta
        penalty = int(((-command[:, (0, 3)]).clip(0).sum()
                       + 2*command[:, 1].clip(0).sum() + 5*command[:, 2].clip(0).sum()))
        false_increase = int(room[:, 1].clip(0).sum())
        short_delta = short_hits(events, short_spans) - short_base
        rank = (-penalty, -false_increase, short_delta, int(room[:, 0].sum()), -int(room[:, 1].sum()),
                int(command[:, 0].sum()))
        row = dict(rank=rank, command=command.tolist(), short_delta=short_delta,
                   rooms={name: pair[:2].tolist() for name, pair in zip(room_names, room, strict=True)},
                   centre=centre, shift=shift, margins=margins, correction=correction)
        trial.append(row)
        if best is None or rank > best[0]:
            best = rank, model, row
            print("new development choice", row, flush=True)
        if short_delta > 0 and false_increase == 0 and penalty <= 4 and (command[:, 1:3] <= 0).all():
            short_rank = (short_delta, int(room[:, 0].sum()), -penalty, -int(room[:, 1].sum()))
            if short_choice is None or short_rank > short_choice[0]:
                short_choice = short_rank, model, row
    _, model, choice = best
    export_choice(out / "candidate", base_bundle, model, choice, data, profile)
    if short_choice is not None and short_choice[1] != model:
        export_choice(out / "short_candidate", base_bundle, short_choice[1], short_choice[2], data, profile)
    write_data(out / "development_choices.json", trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate"))
    for path in ("ami", "icsi", "meeting-plan", "cache", "suffix-cache", "bundle", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--original-cache", type=Path)
    parser.add_argument("--layout", choices=(FRICATION, FRICATION_FAST, LANDMARK), default=FRICATION)
    for sequence in ("audio", "command-train", "command-dev", "command-test", "candidates"):
        parser.add_argument("--" + sequence, type=Path, nargs="+", default=[])
    parser.add_argument("--split", nargs="+", default=["train", "development"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--banks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=20261296)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--initial", default="standard", choices=("standard", "alternate"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.suffix_cache.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    reference, _, _ = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text(encoding="utf-8"))
    if args.stage == "prepare":
        for split in args.split:
            corpus(args, split, reference)
    elif args.stage == "fit":
        data = corpus(args, "train", reference)
        examples, statistics = train_examples(data, profile, args.layout)
        del data
        write_data(args.out / "training_rows.json", statistics)
        trained = train(examples, args.banks, args.seed, args.epochs, args.threads, args.layout, args.initial)
        write_data(args.out / "trained_filters.json", trained)
        development = corpus(args, "development", reference)
        write_data(args.out / "development_reference.json", report(development, profile))
        select(development, profile, trained, args.out, args.bundle)
    else:
        data = corpus(args, "test", reference)
        write_data(args.out / "reference.json", report(data, profile))
        for candidate in args.candidates:
            candidate_profile = json.loads((candidate / "trigger_profile.json").read_text(encoding="utf-8"))
            if candidate_profile["trigger"] != profile["trigger"]:
                raise ValueError("Compare with the original trigger")
            model = load_suffix(candidate)
            if model["layout"] != args.layout:
                raise ValueError("The candidate must use the selected feature layout")
            name = candidate.name
            if name in ("candidate", "short_candidate"):
                name = candidate.parent.name + ("_short" if name == "short_candidate" else "")
            write_data(args.out / (name + ".json"), report(data, profile, model))


if __name__ == "__main__":
    main()
