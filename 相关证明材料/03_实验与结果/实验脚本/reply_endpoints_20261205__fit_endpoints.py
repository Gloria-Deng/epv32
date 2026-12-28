"""Train an INT8 yes ending classifier with explicit confusable word classes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import csv
import json

import numpy as np
import torch
from torch import nn

from endpoint_features import DURATIONS, SIZE, load_powers, receptive_fields
from endpoint_int8 import header
from kws_conversation import meeting_index
from kws_data import round_half_away
from train_kws_temporal import NEAR_WORDS, words_for


AFFIRMATIVES = frozenset(("yeah", "yeh", "yep", "yup"))
END_RIVALS = frozenset(("guess", "less", "gets", "guest", "test", "best", "desk", "press",
                       "rest", "chess", "yeses", "stress", "says", "case", "nice", "place"))
TIMINGS = {
    "forward": np.array([-40, 60, 160, 260]),
    "word-end": np.array([-40, 0, 40, 80]),
}
SEEDS = (20261205, 20261206)


def audio_paths(folders):
    files = {}
    for folder in folders:
        for wav in folder.glob("*.Array1-01.wav"):
            files.setdefault(wav.name.split(".")[0], wav)
    return files


def meetings(annotations, plan):
    with ZipFile(annotations) as archive:
        index = meeting_index(archive)
        seen = set()
        result = {}
        for split, names in plan.items():
            speakers = {item.attrib["global_name"] for name in names for item in index[name]}
            if seen & speakers:
                raise ValueError(f"Shared participants: {seen & speakers}")
            seen.update(speakers)
            result[split] = {name: words_for(archive, index, name, NEAR_WORDS | END_RIVALS)
                             for name in names}
    return result


def arrays(words, near, total, timings, rng):
    known = np.arange(1000, total + 1, 50)
    omit = np.zeros(len(known), dtype=bool)
    for word in words:
        omit |= (known >= word["start_ms"] - 100) & (known <= word["end_ms"] + 520)
    clean = known[~omit]
    data, taken = [], Counter()

    def append(start, end, label, offsets, word):
        end = (end + 5) // 10 * 10
        dur = int(np.argmin(abs(np.asarray(DURATIONS) - (end - start + 70))))
        for delta in offsets:
            time = end + delta
            if 1000 <= time <= total:
                data.append((time, dur, label, end - start <= 275))
                taken[word] += 1

    comparable = [word for word in words if 80 <= word["end_ms"] - word["start_ms"] <= 580]
    for word in comparable:
        append(word["start_ms"], word["end_ms"], 0, timings, "yes")
    for start, end, word in near:
        if not 75 <= end - start <= 1000:
            continue
        if any(start < yes["end_ms"] + 120 and end > yes["start_ms"] - 80 for yes in words):
            continue
        label = 1 if word in AFFIRMATIVES else 2 if word in END_RIVALS else 3
        append(start, end, label, (-30, 30), word)
    for time in rng.choice(clean, min(1400, len(clean)), replace=False):
        data.append((time, int(rng.integers(len(DURATIONS))), 3, False))
        taken["other"] += 1
    return np.asarray(data, dtype=np.int32), dict(taken)


def dataset(train, audio, cache, timings):
    rng = np.random.default_rng(20261203)
    features, labels, short, counts = [], [], [], []
    for name, (words, near) in train.items():
        power = load_powers(audio[name], cache)
        examples, by_word = arrays(words, near, (len(power)-1)*10, timings, rng)
        bank = receptive_fields(power, examples[:, 0])
        features.append(bank[np.arange(len(bank)), examples[:, 1]])
        labels.append(examples[:, 2])
        short.append((examples[:, 2] == 0) & (examples[:, 3] == 1))
        counts.extend(dict(meeting=name, word=word, examples=count) for word, count in sorted(by_word.items()))
    return np.concatenate(features), np.concatenate(labels), np.concatenate(short), counts


def augmented_replies(replay, train, audio, cache, timings):
    """Mix time-compressed training commands with non-target meeting speech in band power."""
    source = load_powers(replay / "continuous.wav", cache)
    manifest = json.loads((replay / "continuous_manifest.json").read_text(encoding="utf-8"))
    clips = [clip for clip in manifest["clips"] if clip["class"] == "yes"]
    rng = np.random.default_rng(20261206)
    context = []
    for name, (targets, _) in train.items():
        power = load_powers(audio[name], cache)
        starts = np.arange(100, len(power)-115, 47)
        usable = np.ones(len(starts), dtype=bool)
        for word in targets:
            usable &= (starts * 10 > word["end_ms"] + 200) | (starts * 10 + 1150 < word["start_ms"])
        context.append((power, starts[usable]))
    positive, negative = [], []
    for clip in clips:
        phrase = source[clip["start_ms"] // 10 : (clip["end_ms"] + 9) // 10]
        if len(phrase) < 8:
            continue
        for _ in range(2):
            duration = int(rng.integers(17, 32))
            speech = np.stack([np.interp(np.linspace(0, len(phrase) - 1, duration),
                                         np.arange(len(phrase)), column)
                               for column in phrase.T], axis=1)
            host, starts = context[int(rng.integers(len(context)))]
            first = int(rng.choice(starts))
            surrounding = host[first:first + 115]
            finish = 65
            existing = surrounding[finish-duration:finish]
            ratios = 10 ** (rng.uniform(-4, 10) / 10)
            scale = ratios * (existing.mean() + 1e-6) / (speech.mean() + 1e-6)
            mix = surrounding.copy()
            mix[finish-duration:finish] += scale * speech
            ends = finish*10 + timings
            lengths = int(np.argmin(abs(np.asarray(DURATIONS) - (duration*10+70))))
            positive.append(receptive_fields(mix, ends)[:, lengths])
            negative.append(receptive_fields(surrounding, ends)[:, lengths])
    yes, other = np.concatenate(positive), np.concatenate(negative)
    labels = np.repeat((0, 3), (len(yes), len(other))).astype(np.int32)
    return np.concatenate((yes, other)), labels, labels == 0


def train_head(x, y, short, seed):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    network = nn.Sequential(nn.Linear(SIZE, 16), nn.ReLU(), nn.Linear(16, 4))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.004)
    inputs = torch.from_numpy(x.astype(np.float32) / 32)
    targets = torch.from_numpy(y.astype(np.int64))
    pools = [np.flatnonzero(y == index) for index in range(4)]
    for epoch in range(1, 19):
        losses = []
        for _ in range(80):
            selected = np.concatenate([generator.choice(pool, count) for pool, count in zip(
                pools, (45, 35, 30, 65), strict=True)])
            emphasis = torch.from_numpy(np.where(short[selected], 1.50, 1.0).astype(np.float32))
            losses_row = nn.functional.cross_entropy(network(inputs[selected]), targets[selected], reduction="none")
            loss = (losses_row * emphasis).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch in (6, 12, 18):
            print(seed, epoch, round(float(np.mean(losses)), 4), flush=True)
            yield epoch, fixed(network, x)


def fixed(network, calibration):
    first, last = network[0], network[2]
    w1, w2 = first.weight.detach().numpy(), last.weight.detach().numpy()
    input_scale = max(abs(w1).max() / 127, 1e-6)
    in_weight = round_half_away(w1 / input_scale).astype(np.int8)
    in_bias = round_half_away(first.bias.detach().numpy() * 32 / input_scale).astype(np.int32)
    pre = calibration.astype(np.int32) @ in_weight.astype(np.int32).T + in_bias
    peak = max(127, np.percentile(pre, 99.9))
    shift = int(np.ceil(np.log2(peak / 120)))
    hidden_scale = (1 << shift) * input_scale / 32
    output_scale = max(abs(w2).max() / 127, 1e-6)
    out_weight = round_half_away(w2 / output_scale).astype(np.int8)
    out_bias = round_half_away(last.bias.detach().numpy() / (hidden_scale * output_scale)).astype(np.int32)
    return dict(input_weights=in_weight, input_bias=in_bias, shift=np.array(shift),
                output_weights=out_weight, output_bias=out_bias, scale=np.array(hidden_scale * output_scale))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "ami", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audio", type=Path, action="append", required=True)
    parser.add_argument("--mix-replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    sources = meetings(args.ami, plan)
    audio = audio_paths(args.audio)
    for mode, offsets in TIMINGS.items():
        x, y, short, rows = dataset(sources["train"], audio, args.cache, offsets)
        if args.mix_replay:
            mixed_x, mixed_y, mixed_short = augmented_replies(args.mix_replay, sources["train"], audio,
                                                              args.cache, offsets)
            x, y, short = (np.concatenate((a, b)) for a, b in ((x, mixed_x), (y, mixed_y), (short, mixed_short)))
            rows.extend(dict(meeting="mixed_training", word=word, examples=int((mixed_y == label).sum()))
                        for word, label in (("yes", 0), ("other", 3)))
        with (args.out / f"{mode}_training.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(mode, len(x), np.bincount(y), int(short.sum()), flush=True)
        for seed in SEEDS:
            for epoch, model in train_head(x, y, short, seed):
                path = args.out / mode / f"{seed}_{epoch}"
                path.mkdir(parents=True, exist_ok=True)
                np.savez(path / "endpoint_weights.npz", **model)
                header(model, path / "reply_weights.h")


if __name__ == "__main__":
    main()
