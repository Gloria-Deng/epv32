"""Compare original and replacement-background training with the same 12×12 network."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from prepare_pets import write_csv


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from diagnose_cifar_transfer import raw_images
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores
from train_cifar_transfer import pixels


def pet_pairs(path):
    with np.load(path) as data:
        views = [pixels(data[name].transpose(0, 3, 1, 2), 12) for name in ("images", "replaced")]
        labels = torch.from_numpy(data["labels"]).long()
    return torch.stack(views), labels


def general(paths, limit):
    rng = np.random.default_rng(120679)
    groups = []
    for path in paths:
        images, labels = raw_images(path)
        sample = rng.permutation(len(labels))[:limit]
        groups.append((pixels(images[sample], 12), torch.from_numpy(labels[sample]).long()))
    return groups


def measure(model, groups):
    scores = {}
    for name, (images, labels) in groups.items():
        good = torch.from_numpy(int8_scores(images, *model).argmax(1)) == labels
        scores[f"{name}_n"] = len(labels)
        scores[name] = int(good.sum())
        for label, kind in ((1, "auto"), (3, "cat"), (5, "dog"), (7, "horse"), (9, "truck"), (6, "frog")):
            subset = labels == label
            scores[f"{name}_{kind}_n"] = int(subset.sum())
            scores[f"{name}_{kind}"] = int(good[subset].sum())
    return scores


def score(result, before, groups):
    normal = ["pets_original", *groups]
    raw_delta = [(result[key] - before[key]) / before[f"{key}_n"] for key in normal]
    swapped = (result["pets_replaced"] - before["pets_replaced"]) / before["pets_replaced_n"]
    return .27 * raw_delta[0] + .66 * np.mean(raw_delta[1:]) + .07 * swapped


def training_bank(pets, general_groups):
    groups = [torch.arange(len(labels)) for _, labels in general_groups]
    expected = torch.cat([labels for _, labels in general_groups])
    images = torch.cat([rgb for rgb, _ in general_groups])
    start = 0
    for index, group in enumerate(groups):
        groups[index] = group + start
        start += len(group)
    categories = [torch.where(pets[1] == label)[0] for label in (3, 5)]
    return images, expected, groups, categories


def train(args, bundle, variant, pets, broad, development, names, calibration, weights, seed):
    rng = torch.Generator().manual_seed(seed)
    images, labels, groups, species = broad
    before = measure(weights, development)
    net = QuadrantNet(bundle / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    net.backbone.c1.requires_grad_(False)
    net.backbone.b1.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": .00085 * args.learning_rate_scale},
        {"params": net.backbone.c2.parameters(), "lr": .00045 * args.learning_rate_scale},
        {"params": net.backbone.b2.parameters(), "lr": .0002 * args.learning_rate_scale},
    ], weight_decay=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00008)
    initial = torch.from_numpy(np.stack([int8_scores(images, *weights), int8_scores(images.flip(-1), *weights)],
                                        axis=1)).float()
    treatment = int(variant == "replacement")
    rows = [dict(start=bundle.name, training=variant, epoch=0, selection=0., **before)]
    selected = None
    for epoch in range(1, args.epochs + 1):
        net.train()
        net.backbone.b1.eval()
        for _ in range(args.steps):
            pet_ids = torch.cat([group[torch.randint(len(group), (24,), generator=rng)] for group in species])
            broad_ids = torch.cat([group[torch.randint(len(group), (42,), generator=rng)] for group in groups])
            pet_pixels = pets[0][:, pet_ids].clone()
            ordinary = images[broad_ids].clone()
            pet_flips = torch.rand(len(pet_ids), generator=rng) < .5
            general_flips = torch.rand(len(broad_ids), generator=rng) < .5
            pet_pixels[:, pet_flips] = pet_pixels[:, pet_flips].flip(-1)
            ordinary[general_flips] = ordinary[general_flips].flip(-1)
            x = torch.cat((pet_pixels[0], pet_pixels[treatment], ordinary)).contiguous(memory_format=torch.channels_last)
            a, b, general_output = net(x).split((len(pet_ids), len(pet_ids), len(broad_ids)))
            target = pets[1][pet_ids]
            pet_loss = (F.cross_entropy(a, target) + F.cross_entropy(b, target)) * .5
            consistency = F.kl_div(F.log_softmax(b / 2, dim=1), F.softmax(a.detach() / 2, dim=1),
                                   reduction="batchmean")
            teacher = F.softmax(initial[broad_ids, general_flips.long()] / 12., dim=1)
            preservation = F.kl_div(F.log_softmax(general_output / 2, dim=1), teacher, reduction="batchmean")
            loss = args.pet_weight * pet_loss + (1. - args.pet_weight) * F.cross_entropy(
                general_output, labels[broad_ids])
            loss = loss + args.preservation * preservation + .12 * consistency
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        candidate = quantize(net, calibration)
        values = measure(candidate, development)
        rank = score(values, before, names)
        row = dict(start=bundle.name, training=variant, epoch=epoch, selection=rank, **values)
        rows.append(row)
        print(bundle.name, variant, epoch, round(rank, 5), [values[name] - before[name] for name in development],
              flush=True)
        if selected is None or rank > selected:
            chosen = args.out / f"{bundle.name}_{variant}"
            chosen.mkdir(exist_ok=True)
            export_candidate(chosen, net, *candidate, (images[:24].numpy(), labels[:24].numpy()))
            write_csv(chosen / "selection.csv", [row])
            selected = rank
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--general-train", type=Path, nargs="+", required=True)
    parser.add_argument("--general-dev", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--pet-weight", type=float, default=.22)
    parser.add_argument("--preservation", type=float, default=.4)
    parser.add_argument("--learning-rate-scale", type=float, default=1.)
    args = parser.parse_args()
    torch.set_num_threads(5)
    torch.manual_seed(20261266)
    args.out.mkdir(parents=True, exist_ok=True)
    pets = pet_pairs(args.data / "training.npz")
    views, labels = pet_pairs(args.data / "development.npz")
    development = dict(pets_original=(views[0], labels), pets_replaced=(views[1], labels))
    names = [path.stem for path in args.general_dev]
    development.update(zip(names, general(args.general_dev, 4000), strict=True))
    gen = general(args.general_train, 5000)
    broad = training_bank(pets, gen)
    calibration = torch.cat([pets[0][0][::3], *(image[::8] for image, _ in gen)])
    rows = []
    for seed, start in enumerate(args.start, 983027):
        original = read_bundle(start)
        for variant in ("original", "replacement"):
            rows.extend(train(args, start, variant, pets, broad, development, names, calibration, original, seed))
    write_csv(args.out / "development.csv", rows)


if __name__ == "__main__":
    main()
