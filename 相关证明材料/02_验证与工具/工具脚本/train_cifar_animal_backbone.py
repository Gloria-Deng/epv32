"""Compare two equal-cost 12×12 retraining runs on the animal confusions."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import CLASSES
from train_cifar_animal_rows import ANIMALS, ranking, VEHICLES
from train_cifar_cat_row import ROOT, SOURCES, load_parts
from train_cifar_multiview import quantize, read_bundle
from train_cifar_pet_rows import export as export_head
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores
from train_cifar_transfer import pixels


SOURCE_MASS = (.36, .16, .14, .12, .22)


def load_pixels(parts):
    return [(pixels(images, 12), labels) for images, labels in parts]


def compare(development, trained, before, sources):
    row = {}
    for name, (images, labels), prior in zip(sources, development, before, strict=True):
        correct = int8_scores(images, *trained).argmax(1) == labels
        row[name+"_corrected"] = int((correct & ~prior).sum())
        row[name+"_regressed"] = int((prior & ~correct).sum())
        for index, cls in enumerate((*CLASSES, "all")):
            take = labels == index if index < len(CLASSES) else np.ones(len(labels), dtype=bool)
            key = f"{name}_{cls}"
            row[key+"_n"] = int(take.sum())
            row[key] = int(correct[take].sum())
            row[key+"_delta"] = row[key] - int(prior[take].sum())
    return row


def measure_teacher(examples, model):
    ordinary, mirror = [], []
    for images, _ in examples:
        ordinary.append(int8_scores(images, *model).astype(np.float32))
        mirror.append(int8_scores(images.flip(-1), *model).astype(np.float32))
    return np.concatenate(ordinary), np.concatenate(mirror)


def train_matching(args, training, development, model):
    gen = torch.Generator().manual_seed(args.seed)
    sources = (*SOURCES, "cifarnet_train_dev")
    before = [int8_scores(x, *model).argmax(1) == labels for x, labels in development]
    teacher, flipped_teacher = measure_teacher(training, model)
    with_flips = torch.from_numpy(np.stack((teacher, flipped_teacher), axis=1))
    images = torch.cat([x for x, _ in training])
    labels = torch.from_numpy(np.concatenate([labels for _, labels in training]))
    source_mass = torch.cat([torch.full((len(y),), weight / len(y))
                             for (_, y), weight in zip(training, SOURCE_MASS, strict=True)])
    animal = torch.isin(labels, torch.tensor(ANIMALS))
    eligible = np.asarray(teacher[:, ANIMALS]).copy()
    eligible[np.asarray(labels)[:, None] == ANIMALS] = -129
    correct_scores = teacher[np.arange(len(labels)), labels.numpy()]
    difficult = animal & torch.from_numpy(eligible.max(1) >= correct_scores-4)
    vehicle = torch.isin(labels, torch.tensor(VEHICLES))
    old_right = torch.from_numpy(teacher.argmax(1)) == labels

    batches = [torch.multinomial(source_mass, args.steps*256, replacement=True, generator=gen).split(256)
               for _ in range(args.epochs)]
    flips = [torch.rand(args.steps, 256, generator=gen) < .5 for _ in range(args.epochs)]
    calibration = torch.cat([x[:256] for x, _ in training])
    metrics = [{"candidate": "original", "epoch": 0, **compare(development, model, before, sources),
                "score": 0.0}]
    animals = torch.tensor(ANIMALS)
    best = 0.0
    for focused in (False, True):
        net = QuadrantNet(args.initial, include_mean=True).to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW([
            {"params": net.head.parameters(), "lr": .0010},
            {"params": (p for p in net.backbone.parameters() if p.requires_grad), "lr": .0004},
        ], weight_decay=.00015)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00007)
        variant = "hard_animals" if focused else "all_classes"
        for epoch, (draws, reflection) in enumerate(zip(batches, flips, strict=True), 1):
            net.train()
            for identities, reflect in zip(draws, reflection, strict=True):
                x, y = images[identities].clone(), labels[identities]
                x[reflect] = x[reflect].flip(-1)
                outputs = net(x.contiguous(memory_format=torch.channels_last))
                frozen = F.softmax(with_flips[identities, reflect.long()]/12, dim=1)
                distillation = F.kl_div(F.log_softmax(outputs/2, dim=1), frozen, reduction="none").sum(1)
                keep = 1 + .8*(vehicle[identities] & old_right[identities])
                supervised = F.cross_entropy(outputs, y, reduction="none")
                if focused:
                    selected = difficult[identities]
                    match = outputs.gather(1, y[:, None])[:, 0]
                    rivals = outputs[:, animals].masked_fill(y[:, None] == animals, -100).max(1).values
                    supervised = supervised*(1 + .45*selected) + .20*selected*F.softplus(rivals-match)
                loss = supervised.mean() + .85*(distillation*keep).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            schedule.step()

            candidate = quantize(net, calibration)
            record = compare(development, candidate, before, sources)
            score = ranking(record, sources)
            metrics.append(dict(candidate=variant, epoch=epoch, **record, score=score))
            print(variant, epoch, round(score, 5),
                  [record[f"{source}_all_delta"] for source in sources], flush=True)
            if score > best:
                best = score
                selected_dir = args.out/"selected"
                selected_dir.mkdir(exist_ok=True)
                export_candidate(selected_dir, net, *candidate,
                                 (development[0][0][:24].numpy(), development[0][1][:24]))
    table(args.out/"end_to_end_development.csv", sorted(metrics, key=lambda row: row["score"], reverse=True))
    if best <= 0:
        export_head(args.out/"selected", args.base, model[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev",
                 "cifarnet-train", "cifarnet-dev", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--initial", type=Path, default=ROOT/"03_实验与结果/模型与权重/image_cifar102_adaptation_20261205__vehicle_selected__model.pt")
    parser.add_argument("--base", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cat_row_20261205/vehicle_learned")
    parser.add_argument("--seed", type=int, default=1205)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    training, development = load_parts(args)
    training = (*training, raw_images(args.cifarnet_train))
    development = (*development, raw_images(args.cifarnet_dev))
    train_matching(args, load_pixels(training), load_pixels(development), read_bundle(args.base))


if __name__ == "__main__":
    main()
