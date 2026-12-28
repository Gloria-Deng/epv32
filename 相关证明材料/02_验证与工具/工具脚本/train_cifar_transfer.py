"""Train matched single- and mixed-source 10×10 classifiers at the existing replay budget."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cifar_pixels import area_pixels, quantized_pixels
from diagnose_cifar_transfer import raw_images
from eval_cifar_flip import margins
from train_cifar_multiview import RELEASE, paired_scores, predictions, quantize, read_bundle, threshold_for_budget
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores, predict, split_indices


def pixels(images, size=10):
    return torch.from_numpy(quantized_pixels(area_pixels(images, size))).float() / 127


def stl_split(labels):
    rng = np.random.default_rng(20261205)
    training, validation = [], []
    for category in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == category))
        held = len(ids) // 5
        training.extend(ids[held:])
        validation.extend(ids[:held])
    return np.asarray(training), np.asarray(validation)


def measure(inputs, labels, parameters, head, threshold):
    first, second, repeated = predictions(*paired_scores(inputs, parameters, head), threshold)
    return int((first == labels).sum()), int((second == labels).sum()), int(repeated.sum())


def rank(rows, baseline, sizes):
    gains = tuple((row[1] - old[1]) / size for row, old, size in zip(rows, baseline, sizes, strict=True))
    return (min(gains), sum(gains), gains[0], -sum(row[2] for row in rows))


def train_run(args, mode, primary, labels, external, external_labels, original_soft,
              calibration, validation, budgets, baseline):
    torch.manual_seed(args.seed)
    batch_rng = torch.Generator().manual_seed(args.seed)
    source_rng = torch.Generator().manual_seed(args.seed + 1)
    net = QuadrantNet(args.initial, include_mean=True).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": .0018},
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .0007},
    ], weight_decay=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00012)
    teacher = F.softmax(original_soft / 2, dim=-1)
    category_indices = {int(label): torch.from_numpy(np.flatnonzero(external_labels == label))
                        for label in np.unique(external_labels)}
    rival = torch.tensor([0, 9, 2, 5, 4, 3, 6, 7, 8, 1])
    axis = torch.linspace(-1, 1, 10)
    border = ((torch.maximum(axis[:, None].abs(), axis[None, :].abs()) - .62) / .38).clamp(0, 1)
    border = border[None, None]
    destination = args.out / mode
    destination.mkdir(parents=True, exist_ok=True)
    best, epochs = None, []
    for epoch in range(1, args.epochs+1):
        net.train()
        for ids in torch.randperm(len(labels), generator=batch_rng).split(256):
            label = labels[ids]
            x = primary[ids].clone()
            replaced = torch.zeros(len(ids), dtype=torch.bool)
            if mode == "mixed-source":
                use_other = torch.rand(len(ids), generator=source_rng) < .28
                for category, available in category_indices.items():
                    mask = (label == category) & use_other
                    spots = mask.nonzero(as_tuple=True)[0]
                    chosen = available[torch.randint(len(available), (len(spots),), generator=source_rng)]
                    x[spots] = external[chosen]
                    replaced[spots] = True
            mirror = torch.rand(len(ids), generator=batch_rng) < .5
            x[mirror] = x[mirror].flip(-1)
            modify = torch.rand(len(ids), generator=batch_rng) < .30
            donors = primary[torch.randint(len(primary), (int(modify.sum()),), generator=batch_rng)]
            soft_border = .62 * border
            donor_colors = F.avg_pool2d(donors, 3, stride=1, padding=1, count_include_pad=False)
            x[modify] = x[modify] * (1-soft_border) + donor_colors * soft_border
            x = torch.round(x * 127) / 127
            logits = net(x.contiguous(memory_format=torch.channels_last))
            paired = rival[label] != label
            true = logits.gather(1, label[:, None]).squeeze(1)
            alternative = logits.gather(1, rival[label][:, None]).squeeze(1)
            separation = (F.softplus(alternative-true)*paired).mean()
            retain = ~replaced
            anchor = teacher[ids[retain], mirror[retain].long()]
            loss = F.cross_entropy(logits, label) + .23 * separation
            loss += .8 * F.kl_div(F.log_softmax(logits[retain]/2, dim=-1), anchor, reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch not in (1, args.epochs) and epoch % 2:
            continue
        parameters, head = quantize(net, calibration)
        margins_on_train = int8_scores(calibration, parameters, head).astype(np.int16)
        threshold = threshold_for_budget(margins_on_train, budgets)
        measured = [measure(inputs, target, parameters, head, threshold) for inputs, target in validation]
        setting = rank(measured, baseline, [len(target) for _, target in validation])
        row = dict(mode=mode, seed=args.seed, epoch=epoch, threshold=threshold,
                   calibration_replays=int((margins(margins_on_train) <= threshold).sum()),
                   cifar_single=measured[0][0], cifar_correct=measured[0][1], cifar_replays=measured[0][2],
                   stl_single=measured[1][0], stl_correct=measured[1][1], stl_replays=measured[1][2], rank=setting)
        epochs.append(row)
        print(json.dumps(row), flush=True)
        if best is None or setting > best:
            best = setting
            builtin, target = validation[0]
            export_candidate(destination, net, parameters, head, (builtin[:24].numpy(), target[:24]))
            (destination/"selection.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
    return epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "stl", "out", "initial"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    raw, labels = raw_images(args.train)
    cifar = pixels(raw)
    del raw
    ext, ext_labels = raw_images(args.stl)
    stl = pixels(ext)
    del ext
    valid_idx, train_idx = split_indices(len(labels))
    stl_train, stl_valid = stl_split(ext_labels)
    calibration = cifar[train_idx[:2048]]
    primary, training_labels = cifar[train_idx], torch.from_numpy(labels[train_idx])
    validation = ((cifar[valid_idx], labels[valid_idx]), (stl[stl_valid], ext_labels[stl_valid]))
    release, head = read_bundle(RELEASE)
    budget = int((margins(int8_scores(calibration, release, head).astype(np.int16)) <= 10).sum())
    baseline = [measure(inputs, target, release, head, 10) for inputs, target in validation]
    print("Formal validation", baseline, "replay budget", budget, flush=True)
    anchor = QuadrantNet(RELEASE / "model.pt", include_mean=True).to(memory_format=torch.channels_last).eval()
    original = predict(anchor, primary.contiguous(memory_format=torch.channels_last))
    flipped = predict(anchor, primary.flip(-1).contiguous(memory_format=torch.channels_last))
    teacher = torch.stack((original, flipped), dim=1)
    comparison = []
    for mode in ("cifar-only", "mixed-source"):
        comparison.extend(train_run(args, mode, primary, training_labels, stl[stl_train], ext_labels[stl_train],
                                    teacher, calibration, validation, budget, baseline))
    with (args.out/"training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)


if __name__ == "__main__":
    main()
