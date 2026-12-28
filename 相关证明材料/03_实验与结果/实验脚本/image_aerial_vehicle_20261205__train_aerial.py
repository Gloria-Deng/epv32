"""Fine-tune the existing one-pass classifier on aerial crops with matched rotation training."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from prepare_aerial import read, write


ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(BENCH / "image_domain_train_20261205"))
from train_domains import exported_version, preservation
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores
from train_cifar_multiview import read_bundle
from train_cifar_transfer import pixels
from diagnose_cifar_transfer import raw_images


REFERENCE = BENCH / "image_vehicle_view_20261205/weights/small_ordinary_ordinary"


def arrays(path, mode):
    with np.load(path) as data:
        source = data[mode]
        labels = data["labels"]
    if source.ndim == 5:
        source = source[-1]
    return pixels(source.transpose(0, 3, 1, 2), 12), torch.from_numpy(labels).long()


def ground_data(args):
    ground_x, ground_y = arrays(args.road / "training.npz", "images")
    rgb, y = raw_images(args.cifar_training)
    gen = np.random.default_rng(20261429)
    indices = np.concatenate([gen.permutation(np.flatnonzero(y == class_id))[:280] for class_id in range(10)])
    ground_x = torch.cat((ground_x, pixels(rgb[indices], 12)))
    ground_y = torch.cat((ground_y, torch.from_numpy(y[indices]).long()))
    teacher = read_bundle(REFERENCE)
    scores = torch.from_numpy(int8_scores(ground_x, *teacher)).float()
    return ground_x, ground_y, scores


def training_data(args):
    marked, label = arrays(args.training / "inputs.npz", "marked")
    jitter, _ = arrays(args.training / "inputs.npz", "jitter")
    air = torch.stack((marked, jitter))
    ground = ground_data(args)
    return air, label, ground


def validation_data(args):
    chosen = read(args.policy)[0]["mode"]
    dev, target = arrays(args.development / "inputs.npz", chosen)
    marked, marked_y = arrays(args.development / "inputs.npz", "marked")
    road, road_y = arrays(args.road / "development.npz", "images")
    cifar, labels = raw_images(args.cifar_development)
    return dict(air=(dev, target), marked=(marked, marked_y), road=(road, road_y),
                cifar=(pixels(cifar, 12), torch.from_numpy(labels).long()))


def measure(weights, validation):
    result = {}
    for name, (inputs, target) in validation.items():
        expected = target.numpy()
        predicted = int8_scores(inputs, *weights).argmax(1)
        correct = predicted == expected
        result[name] = int(correct.sum())
        result[name + "_n"] = len(expected)
        for name_class, label in (("car", 1), ("truck", 9)):
            mask = expected == label
            result[f"{name}_{name_class}"] = int(correct[mask].sum())
            result[f"{name}_{name_class}_n"] = int(mask.sum())
    return result


def score(row, before):
    keys = ("air_car", "air_truck", "marked_car", "marked_truck", "road", "cifar")
    weights = (.20, .28, .06, .12, .16, .18)
    change = [(row[k] - before[k]) / max(1, row[k + "_n"]) for k in keys]
    return sum(weight * delta for weight, delta in zip(weights, change, strict=True))


def train(start, seed, mode, data, validation, calibration, before, epochs, out, *,
          evaluate=measure, rank_candidate=score):
    net = QuadrantNet(start / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    initial = deepcopy(net.state_dict())
    net.backbone.c1.requires_grad_(False)
    net.backbone.b1.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": net.backbone.c2.parameters(), "lr": .00055},
        {"params": net.backbone.b2.parameters(), "lr": .00022},
        {"params": net.head.parameters(), "lr": .00115},
    ], weight_decay=.00014)
    generator = torch.Generator().manual_seed(seed)
    air, labels, (ground, ground_labels, teacher) = data
    categories = [torch.where(labels == label)[0] for label in (1, 9)]
    results, best = [], None
    for epoch in range(1, epochs + 1):
        net.train()
        net.backbone.b1.eval()
        for _ in range(56):
            positions = torch.cat([ids[torch.randint(len(ids), (44,), generator=generator)]
                                   for ids in categories])
            camera_views = torch.randint(2, (len(positions),), generator=generator)
            scratch = air[camera_views, positions]
            turns = torch.randint(4, (len(positions),), generator=generator)
            flips = torch.rand(len(positions), generator=generator) < .5
            scratch[flips] = scratch[flips].flip(-1)
            if mode == "rotation":
                for angle in (1, 2, 3):
                    mask = turns == angle
                    scratch[mask] = scratch[mask].rot90(angle, dims=(-2, -1))
            ground_ids = torch.randint(len(ground), (96,), generator=generator)
            stacked = torch.cat((scratch, ground[ground_ids])).contiguous(memory_format=torch.channels_last)
            aerial_output, ground_output = net(stacked).split((len(scratch), len(ground_ids)))
            aerial_loss = F.cross_entropy(aerial_output, labels[positions])
            ground_loss = F.cross_entropy(ground_output, ground_labels[ground_ids])
            distillation = preservation(ground_output, teacher[ground_ids], ground_labels[ground_ids])
            loss = .65 * aerial_loss + .35 * ground_loss + .35 * distillation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch not in (max(1, epochs // 2), epochs):
            continue
        for fraction in (.40, .70, 1.):
            candidate, weights = exported_version(net, initial, fraction, calibration)
            row = evaluate(weights, validation)
            rank = rank_candidate(row, before)
            results.append(dict(start=start.name, treatment=mode, epoch=epoch, fraction=fraction,
                                ordering=rank, **row))
            print(start.name, mode, epoch, fraction, "air", row["air"], "truck", row["air_truck"],
                  "road", row["road"], "cifar", row["cifar"], flush=True)
            if best is None or rank > best[0]:
                best = (rank, candidate, weights, results[-1])
    folder = out / f"{start.name}_{mode}"
    folder.mkdir(exist_ok=True)
    _, candidate, weights, selected = best
    export_candidate(folder, candidate, *weights, (ground[:24].numpy(), ground_labels[:24].numpy()))
    return results, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "development", "road", "cifar-training", "cifar-development", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(5)
    data = training_data(args)
    validation = validation_data(args)
    before = measure(read_bundle(REFERENCE), validation)
    calibration = torch.cat((data[0][0], data[2][0][::3]))
    history, chosen = [], []
    for seed, origin in enumerate(args.start, 98121):
        for mode in ("plain", "rotation"):
            rows, result = train(origin, seed, mode, data, validation, calibration, before, args.epochs, args.out)
            history.extend(rows)
            chosen.append(result)
    write(args.out / "development.csv", history)
    write(args.out / "selected.csv", chosen)


if __name__ == "__main__":
    main()
