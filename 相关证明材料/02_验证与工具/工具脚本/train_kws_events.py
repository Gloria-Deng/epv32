"""Fine-tune the existing keyword model on causal one-second speech windows."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from kws_data import (CLASSES, CLIP_SAMPLES, SAMPLE_RATE, TARGET_CLASS, VALIDATION_BACKGROUND,
                      collect_split, features_from_pcm, load_samples, read_wav_pcm16)
from kws_model import forward_int8, load_float_model, quantize_state, state_from_torch
from kws_stream_eval import speech_span
from train_kws import DEFAULT_SAMPLES, MODEL_INPUT_DIVISOR, load_quant_bundle, write_quant_bundle

SEED = 20261204
SILENCE = CLASSES.index("silence")
UNKNOWN = CLASSES.index("unknown")


def add_clip(window, pcm, start, gain=1.0):
    begin, end = max(0, start), min(len(window), start + len(pcm))
    if end > begin:
        window[begin:end] += gain * pcm[begin - start:end - start]


def batches(values, count=128):
    return (values[start:start + count] for start in range(0, len(values), count))


def build_training_data(root, published, output, recent=False, extra_noise=(), noise_reduction=False,
                        standard_mel=False):
    rng = np.random.default_rng(SEED)
    grouped = [[] for _ in CLASSES]
    for item, label in collect_split(root, "train"):
        grouped[label].append(item)
    excluded = set()
    for split in ("validation", "testing"):
        excluded.update(Path(name).name.split("_nohash_")[0] for name in
                        (root / f"{split}_list.txt").read_text(encoding="utf-8").splitlines())
    speakers = {item.name.split("_nohash_")[0] for group in grouped
                for item in group if isinstance(item, Path)}
    if excluded & speakers:
        raise ValueError("Training and held-out lists share speakers")

    @lru_cache(maxsize=512)
    def waveform(item, trim=False):
        if isinstance(item, tuple):
            clip, start = item
            return read_wav_pcm16(clip)[start:start + CLIP_SAMPLES]
        pcm = read_wav_pcm16(item)
        return speech_span(pcm) if trim else pcm

    noise = [read_wav_pcm16(path) for path in sorted((root / "_background_noise_").glob("*.wav"))
             if path.name != VALIDATION_BACKGROUND]
    noise.extend(read_wav_pcm16(path) for path in extra_noise)
    noise = [pcm / np.sqrt(np.mean(pcm ** 2)) for pcm in noise]

    def background(probability):
        if rng.random() >= probability:
            return np.zeros(CLIP_SAMPLES)
        pcm = noise[rng.integers(len(noise))]
        start = rng.integers(len(pcm) - CLIP_SAMPLES + 1)
        limits = (-44, -26) if extra_noise else (-44, -31)
        return pcm[start:start + CLIP_SAMPLES].copy() * 10 ** (rng.uniform(*limits) / 20)

    def draw(label):
        return grouped[label][rng.integers(len(grouped[label]))]

    def store(pcm, label, arrays, labels):
        pcm = np.clip(pcm, -1.0, 32767 / 32768)
        arrays.append(features_from_pcm(pcm, noise_reduction, standard_mel=standard_mel))
        labels.append(label)
        if (noise_reduction or standard_mel) and arrays is aligned:
            raw_aligned.append(features_from_pcm(pcm))

    original, original_labels, aligned, aligned_labels = [], [], [], []
    raw_aligned = []
    used = set()
    for label, clips in enumerate(grouped):
        size = 5000 if label == UNKNOWN else 1200
        for index in rng.permutation(len(clips))[:size]:
            item = clips[index]
            used.add(item)
            pcm = waveform(item)
            if extra_noise and label != SILENCE:
                frame = background(0.45)
                add_clip(frame, pcm, 0, gain=1.0)
                pcm = frame
            store(pcm, label, original, original_labels)

    related = [index for index in range(len(CLASSES)) if index not in (TARGET_CLASS, SILENCE)]
    for _ in range(7600):
        item = draw(TARGET_CLASS)
        pcm = waveform(item, True)
        used.add(item)

        if recent:
            age = int(rng.uniform(-0.11, 0.36) * SAMPLE_RATE)
            start = CLIP_SAMPLES - len(pcm) - age
        else:
            start = int(rng.integers(-len(pcm) // 4, CLIP_SAMPLES - 3 * len(pcm) // 4 + 1))
        frame = background(0.8 if extra_noise else 0.55)
        if rng.random() < 0.45:
            other = draw(rng.choice(related))
            used.add(other)
            distractor = waveform(other, True)
            gap = int(rng.uniform(0.04, 0.45) * SAMPLE_RATE)
            if rng.random() < 0.75:
                add_clip(frame, distractor, start - gap - len(distractor), gain=0.65)
            else:
                add_clip(frame, distractor, start + len(pcm) + gap, gain=0.65)
        add_clip(frame, pcm, start, gain=rng.uniform(0.65, 1.15))
        store(frame, TARGET_CLASS, aligned, aligned_labels)

    for index in range(17400):
        label = UNKNOWN if index % 4 == 0 else int(rng.choice(related))
        item = draw(label)
        used.add(item)
        frame = background(0.8 if extra_noise else 0.55)
        pcm = waveform(item, True)
        start = int(rng.integers(-len(pcm) // 3, CLIP_SAMPLES - len(pcm) // 2 + 1))
        if recent and index % 5 == 0:
            old = draw(TARGET_CLASS)
            used.add(old)
            old_pcm = waveform(old, True)
            old_end = CLIP_SAMPLES - int(rng.uniform(0.54, 0.95) * SAMPLE_RATE)
            add_clip(frame, old_pcm, old_end - len(old_pcm))
            start = max(start, old_end + int(rng.uniform(0.04, 0.22) * SAMPLE_RATE))
        elif rng.random() < 0.45:
            other = draw(rng.choice(related))
            used.add(other)
            distractor = waveform(other, True)
            gap = int(rng.uniform(0.02, 0.32) * SAMPLE_RATE)
            add_clip(frame, distractor, start - gap - len(distractor), gain=0.65)
        elif index % 12 == 0:
            other = draw(TARGET_CLASS)
            used.add(other)
            tail = waveform(other, True)[-int(0.12 * SAMPLE_RATE):]
            add_clip(frame, tail, -int(rng.uniform(0, 0.075) * SAMPLE_RATE), gain=0.75)
        add_clip(frame, pcm, start, gain=rng.uniform(0.65, 1.15))
        store(frame, label, aligned, aligned_labels)

    aligned, aligned_labels = np.stack(aligned), np.asarray(aligned_labels)
    q, _, _ = load_quant_bundle(published)
    reference_input = np.stack(raw_aligned) if noise_reduction or standard_mel else aligned
    logits = np.concatenate([forward_int8(chunk, q, want_layers=False)[0]
                             for chunk in batches(reference_input)]).astype(np.int16)
    competitors = np.delete(logits, TARGET_CLASS, axis=1).max(axis=1)
    hard = (aligned_labels != TARGET_CLASS) & (logits[:, TARGET_CLASS] >= competitors - 4)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "training_windows.npz", original=np.stack(original), original_labels=original_labels,
                        aligned=aligned, aligned_labels=aligned_labels, hard=hard)
    rows = sorted({(item[0] if isinstance(item, tuple) else item).relative_to(root).as_posix()
                   for item in used})
    (output / "training_recordings.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Original windows {len(original)}, aligned {len(aligned)}, hard negatives {hard.sum()}", flush=True)


def train(args):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data / "training_windows.npz") as saved:
        original, aligned = saved["original"], saved["aligned"]
        original_labels, aligned_labels, hard = saved["original_labels"], saved["aligned_labels"], saved["hard"]
    x = np.concatenate((original, aligned))
    labels = np.concatenate((original_labels, aligned_labels))
    samples_per_epoch = len(original) + len(aligned)
    if args.conversation_windows:
        with np.load(args.conversation_windows) as conversation:
            x = np.concatenate((x, conversation["x"]))
            labels = np.concatenate((labels, conversation["labels"]))
        samples_per_epoch = len(x)
    training_weights = np.ones(len(x))
    if args.variant == "hard":
        training_weights[len(original):len(original) + len(aligned)][hard] = 3.0
    distribution = training_weights / training_weights.sum()
    calibration = np.concatenate((original[rng.permutation(len(original))[:1024]],
                                  aligned[rng.permutation(len(aligned))[:1024]]))
    data = torch.from_numpy(x.transpose(0, 2, 1).copy()).float() / MODEL_INPUT_DIVISOR
    labels = torch.from_numpy(labels).long()
    model = load_float_model(args.initialize)
    if args.jitter:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(torch.randn_like(parameter) * args.jitter)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 5)
    sample_x, sample_y, _, _ = load_samples(DEFAULT_SAMPLES)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.variant == "original":
            indices = rng.integers(len(original), size=samples_per_epoch)
        elif args.variant == "aligned":
            indices = rng.permutation(len(x))
        else:
            indices = rng.choice(len(x), samples_per_epoch, p=distribution)
        for batch in batches(indices, 256):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data[batch])
            target = labels[batch]
            loss = F.cross_entropy(prediction, target)
            margin = prediction[:, TARGET_CLASS] - torch.logsumexp(
                torch.cat((prediction[:, :TARGET_CLASS], prediction[:, TARGET_CLASS + 1:]), dim=1), dim=1)
            loss += 0.5 * F.binary_cross_entropy_with_logits(margin, (target == TARGET_CLASS).float())
            loss.backward()
            optimizer.step()
        schedule.step()
        output = args.out / f"epoch{epoch:02}"
        state = state_from_torch(model)
        q = quantize_state(state, calibration, input_scale=1 / MODEL_INPUT_DIVISOR)
        write_quant_bundle(output, q, sample_x, sample_y, "streaming-" + args.variant)
        torch.save(model.state_dict(), output / "model.pt")
        (output / "training.json").write_text(json.dumps({"variant": args.variant, "seed": args.seed,
            "epoch": epoch, "steps_per_epoch": (samples_per_epoch + 255) // 256,
            "lr": args.lr, "jitter": args.jitter}, indent=2) + "\n",
            encoding="utf-8")
        print(f"{args.variant} seed {args.seed} epoch {epoch}: last loss {float(loss.detach()):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--speech-root", type=Path, required=True)
    prep.add_argument("--published", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--recent-target", action="store_true", help="train for recent words and include stale words as negatives")
    prep.add_argument("--noise-background", type=Path, nargs="+", default=(), help="additional training-only noise WAVs")
    prep.add_argument("--noise-reduction", action="store_true", help="normalize steady energy separately in each band")
    prep.add_argument("--standard-mel", action="store_true", help="place Mel-spaced filter edges on the Hz grid")
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--initialize", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--variant", choices=("original", "aligned", "hard"), required=True)
    fit.add_argument("--epochs", type=int, default=6)
    fit.add_argument("--seed", type=int, default=SEED)
    fit.add_argument("--threads", type=int, default=6)
    fit.add_argument("--lr", type=float, default=0.001)
    fit.add_argument("--jitter", type=float, default=0., help="standard deviation of the second initialization")
    fit.add_argument("--conversation-windows", type=Path, help="labeled training windows from meeting recordings")
    args = parser.parse_args()
    if args.command == "prepare":
        build_training_data(args.speech_root, args.published, args.out, args.recent_target,
                            args.noise_background, args.noise_reduction, args.standard_mel)
    else:
        train(args)


if __name__ == "__main__":
    main()
