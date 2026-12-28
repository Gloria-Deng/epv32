"""Train the 10×10 quadrant model on matched 32×32 teacher and INT8 student views."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_flip import image_batches, margins
from train_cifar_int8 import forward_int8, make_int8_model
from train_cifar_quadrants import (
    ROOT, QuadrantNet, export_candidate, int8_parameters, int8_scores, load_head,
    load_model, quantize_head, split_indices, write_csv,
)
from train_cifar_retrained import dataset
from train_cifar_teacher import teacher_model


RELEASE = ROOT / "03_实验与结果/results/bench/cifar10x10_20261204"
STARTS = ROOT / "03_实验与结果/results/bench/temporal_size_20261204/training_starts"
RELEASE_MARGIN = 10
VIEWS = ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3))


def read_bundle(directory):
    model = load_model(str(directory / "cifar_int8.h"), str(ROOT))
    return int8_parameters(model.graph), load_head(directory / "cifar_quadrants.npz")


@torch.inference_mode()
def prepare_views(raw, train, checkpoint, device):
    teacher = teacher_model().to(device, memory_format=torch.channels_last).eval()
    teacher.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    student_views, teacher_views = [], []
    source = raw[train]
    for dy, dx in VIEWS:
        rows = (torch.arange(32) - dy).clamp(0, 31)
        columns = (torch.arange(32) - dx).clamp(0, 31)
        student_parts, teacher_parts = [], []
        for batch in source.split(512):
            view = batch[:, :, rows[:, None], columns[None, :]]
            pixels = quantized_pixels(area_pixels(view.numpy(), 10))
            student_parts.append(torch.from_numpy(pixels))
            images = (view.to(device, dtype=torch.float32) / 127.5 - 1).contiguous(
                memory_format=torch.channels_last)
            teacher_parts.append(torch.stack((teacher(images), teacher(images.flip(-1))), dim=1).cpu())
        student_views.append(torch.cat(student_parts))
        teacher_views.append(torch.cat(teacher_parts))
        print(f"prepared translation ({dy}, {dx})", flush=True)
    return torch.stack(student_views).to(device), torch.stack(teacher_views).to(device)


def paired_scores(pixels, parameters, head):
    scores = int8_scores(pixels, parameters, head).astype(np.int16)
    mirror = int8_scores(pixels.flip(-1), parameters, head).astype(np.int16)
    return scores, mirror


def predictions(scores, mirror, threshold):
    gaps = margins(scores)
    repeated = gaps <= threshold
    summed = scores.copy()
    summed[repeated] += mirror[repeated]
    return scores.argmax(axis=1), summed.argmax(axis=1), repeated


def threshold_for_budget(scores, budget):
    counts = np.bincount(margins(scores), minlength=255).cumsum()
    return int(np.flatnonzero(counts <= budget)[-1]) if counts[0] <= budget else -1


def quantize(net, calibration):
    backbone = deepcopy(net.backbone).cpu().double().eval()
    parameters = make_int8_model(backbone, calibration.numpy(), input_scale=1 / 127)
    _, activations = forward_int8(calibration.numpy(), parameters, want_layers=True)
    head = quantize_head(net.head.weight.detach().cpu().numpy(), net.head.bias.detach().cpu().numpy(),
                         activations["l2"], parameters["S"]["l2"])
    return parameters, head


def train_run(initial, seed, mode, views, teacher, labels, calibration, valid, valid_labels,
              budget, epochs, out, device):
    torch.manual_seed(seed)
    sampler = torch.Generator(device=device).manual_seed(seed)
    net = QuadrantNet(initial, include_mean=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": 0.003},
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": 0.0012},
    ], weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        net.train()
        for indices in torch.randperm(len(labels), device=device, generator=sampler).split(256):
            draw = torch.randint(0, 8, (len(indices),), device=device, generator=sampler)
            view = draw.clamp(max=4)
            view[draw > 4] = 0
            samples = views[view, indices].float() / 127
            images = torch.cat((samples, samples.flip(-1))).contiguous(memory_format=torch.channels_last)
            logits = net(images).reshape(2, len(indices), 10)
            targets = labels[indices]
            loss = F.cross_entropy(logits.flatten(0, 1), targets.repeat(2))
            if mode == "teacher":
                temperature = 3.0
                teacher_targets = F.softmax(teacher[view, indices] / temperature, dim=-1).mean(dim=1)
                log_probs = F.log_softmax(logits / temperature, dim=-1)
                distill = F.kl_div(log_probs, teacher_targets.expand_as(log_probs),
                                   reduction="sum") / (2 * len(indices))
                probs = F.softmax(logits, dim=-1)
                mean_log = probs.mean(dim=0).clamp_min(1e-8).log().expand_as(probs)
                agreement = F.kl_div(mean_log, probs, reduction="sum") / (2 * len(indices))
                loss = 0.65 * loss + 0.35 * temperature**2 * distill + 0.30 * agreement
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 2 and epoch not in (1, epochs):
            continue
        net.eval()
        parameters, head = quantize(net, calibration)
        calibration_scores = int8_scores(calibration, parameters, head).astype(np.int16)
        threshold = threshold_for_budget(calibration_scores, budget)
        original, balanced, repeated = predictions(*paired_scores(valid, parameters, head), threshold)
        metric = (int((balanced == valid_labels).sum()), int((original == valid_labels).sum()))
        history.append((out.name, epoch, *metric, threshold,
                        int((margins(calibration_scores) <= threshold).sum()), int(repeated.sum())))
        print(f"{out.name} epoch {epoch}: single {metric[1]}, balanced {metric[0]}, threshold {threshold}, "
              f"{repeated.sum()} repeated", flush=True)
        if best is None or metric > best[0]:
            best = metric, epoch, threshold, original, balanced, repeated
            export_candidate(out, net, parameters, head, (valid[:24].numpy(), valid_labels[:24]))
    return best, history


def train(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    raw, labels = dataset(args.train, raw=True)
    valid_indices, train_indices = split_indices(len(labels))
    valid = torch.from_numpy(area_pixels(raw[valid_indices].numpy(), 10) / 127.5 - 1)
    calibration = torch.from_numpy(area_pixels(raw[train_indices[:2048]].numpy(), 10) / 127.5 - 1)
    valid_labels = labels[valid_indices].numpy()
    release = read_bundle(RELEASE)
    release_scores = int8_scores(calibration, *release).astype(np.int16)
    budget = int((margins(release_scores) <= RELEASE_MARGIN).sum())
    release_results = predictions(*paired_scores(valid, *release), RELEASE_MARGIN)
    release_one, release_balanced, release_repeated = release_results
    print(f"released validation: single {(release_one == valid_labels).sum()}, "
          f"balanced {(release_balanced == valid_labels).sum()}, {release_repeated.sum()} repeated, "
          f"calibration repeat budget {budget}/2048", flush=True)
    views, teacher = prepare_views(raw, train_indices, args.teacher, device)
    labels = labels[train_indices].to(device)
    summary, history = [], []
    for start in (1, 2):
        for mode in ("control", "teacher"):
            name = f"init{start}_{mode}"
            selected, rows = train_run(STARTS / f"init{start}.pt", 20261210 + start, mode, views,
                                       teacher, labels, calibration, valid, valid_labels, budget,
                                       args.epochs, args.out / name, device)
            history.extend(rows)
            (balanced_correct, single_correct), epoch, threshold, original, balanced, repeated = selected
            summary.append((name, epoch, balanced_correct, single_correct, threshold, int(repeated.sum())))
            write_csv(args.out / name / "validation.csv",
                      ("index", "label", "release_single", "release_balanced", "release_repeated",
                       "single", "balanced", "repeated"),
                      zip(valid_indices.tolist(), valid_labels, *release_results,
                          original, balanced, repeated))
    summary.sort(key=lambda row: (row[2], row[3]), reverse=True)
    write_csv(args.out / "training.csv",
              ("model", "epoch", "balanced_correct", "single_correct", "threshold",
               "calibration_repeated", "validation_repeated"),
              history)
    write_csv(args.out / "selection.csv",
              ("model", "epoch", "balanced_correct", "single_correct", "threshold", "validation_repeated"),
              [*summary, ("released", "", int((release_balanced == valid_labels).sum()),
                          int((release_one == valid_labels).sum()), RELEASE_MARGIN, int(release_repeated.sum()))])
    name, epoch, balanced, single, threshold, _ = summary[0]
    print(f"selected {name} epoch {epoch}, single {single}, balanced {balanced}, margin {threshold}",
          flush=True)


def evaluate(args):
    release = read_bundle(RELEASE)
    candidate = read_bundle(args.candidate)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in args.test:
        name = path.stem.removesuffix("_data")
        chunks = []
        for pixels, expected in image_batches(path, None, 10):
            inputs = torch.from_numpy(pixels.transpose(0, 3, 1, 2).astype(np.float64) / 127)
            released = predictions(*paired_scores(inputs, *release), RELEASE_MARGIN)
            proposed = predictions(*paired_scores(inputs, *candidate), args.margin)
            chunks.append(np.column_stack((expected, *released, *proposed)))
        rows = np.concatenate(chunks)
        labels, release_single, release_balanced, release_repeat, single, balanced, repeat = rows.T
        write_csv(args.out / f"{name}_images.csv",
                  ("index", "label", "release_single", "release_balanced", "release_repeated",
                   "candidate_single", "candidate_balanced", "candidate_repeated"),
                  zip(range(len(rows)), *rows.T))
        for mode, old, new in (("single", release_single, single), ("balanced", release_balanced, balanced)):
            for category in ("all", *range(10)):
                subset = np.ones(len(labels), dtype=bool) if category == "all" else labels == category
                old_correct, new_correct = old[subset] == labels[subset], new[subset] == labels[subset]
                summary.append((name, mode, category, int(subset.sum()), int(old_correct.sum()),
                                int(new_correct.sum()), int((~old_correct & new_correct).sum()),
                                int((old_correct & ~new_correct).sum()),
                                int(release_repeat[subset].sum()) if mode == "balanced" else 0,
                                int(repeat[subset].sum()) if mode == "balanced" else 0))
    write_csv(args.out / "test_summary.csv",
              ("dataset", "mode", "class", "total", "release_correct", "candidate_correct",
               "corrected", "new_errors", "release_repeated", "candidate_repeated"),
              summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("train", type=Path)
    fit.add_argument("--teacher", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--threads", type=int, default=8)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    compare = commands.add_parser("evaluate")
    compare.add_argument("--test", type=Path, nargs="+", required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--margin", type=int, required=True)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
