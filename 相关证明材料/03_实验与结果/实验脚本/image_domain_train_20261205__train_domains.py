"""Train the same INT8 network with and without source-specific teacher scores."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
from diagnose_cifar_transfer import raw_images, table
from select_cifar_shift import recalibrate_norms
from train_cifar_multiview import RELEASE, quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores, split_indices
from train_cifar_transfer import pixels, stl_split


BENCH = ROOT/"results"/"bench"
VEHICLE = BENCH/"image_cifar102_adaptation_20261205"/"vehicle_selected"
ROAD = BENCH/"image_vehicle_margin_20261205"/"weights"/"retain_ordinary"
RETAIN = BENCH/"image_subject_scale_20261205"/"weights"/"retain"
DOMAINS = ("cifar", "cifar102", "stl", "context", "coco", "bdd")
GROUPS = (("car", 1), ("cat", 3), ("dog", 5), ("truck", 9))
LOSS_WEIGHTS = (.43, .25, .075, .09, .055, .10)
SAMPLE_COUNTS = (4, 4, 9, 5, 26)
TEACHERS = {"cifar": (RELEASE, .9), "cifar102": (VEHICLE, 1.15), "context": (ROAD, .75), "bdd": (ROAD, .7)}


def load(path):
    x, y = raw_images(path)
    return pixels(x, 12), torch.from_numpy(y).long()


def split_data(args):
    raw_x, raw_y = raw_images(args.cifar)
    x, y = pixels(raw_x, 12), torch.from_numpy(raw_y).long()
    dev, train = split_indices(len(y))
    stl_x, stl_y = load(args.stl)
    stl_train, stl_dev = stl_split(stl_y.numpy())
    training = {
        "cifar": (x[train], y[train]),
        "cifar102": load(args.shift_train),
        "stl": (stl_x[stl_train], stl_y[stl_train]),
        "context": load(args.context_train),
        "coco": load(args.coco_train),
        "bdd": load(args.bdd/"training.npz"),
    }
    development = {
        "cifar": (x[dev], y[dev]),
        "cifar102": load(args.shift_dev),
        "stl": (stl_x[stl_dev], stl_y[stl_dev]),
        "context": load(args.context_dev),
        "coco": load(args.coco_dev),
        "bdd": load(args.bdd/"development.npz"),
    }
    with np.load(args.bdd/"training.npz") as data:
        zoom = pixels(data["closeups"].transpose(0, 3, 1, 2), 12)
    return training, development, pixels(raw_x[train.numpy()], 10), zoom


def separate(y):
    return [torch.where(y == index)[0] for index in y.unique().tolist()]


def draw(classes, each, rng):
    return torch.cat([rows[torch.randint(len(rows), (each,), generator=rng)] for rows in classes])


def teacher_for_inputs(x, bundle, balanced=False):
    model = read_bundle(bundle)
    raw = torch.from_numpy(int8_scores(x, *model).astype(np.float32))
    flip = torch.from_numpy(int8_scores(x.flip(-1), *model).astype(np.float32))
    if balanced:
        scores = raw.topk(2, dim=1).values
        reflected = flip.topk(2, dim=1).values
        raw, flip = (torch.where((margin[:, 0]-margin[:, 1])[:, None] <= 10, (raw+flip)/2, base)
                     for base, margin in ((raw, scores), (flip, reflected)))
    return torch.stack((raw, flip))


def supervised_targets(training, official, zoom):
    return {domain: teacher_for_inputs(official if domain == "cifar" else training[domain][0],
                                      bundle, balanced=domain == "cifar")
            for domain, (bundle, _) in TEACHERS.items()} | {"zoom": teacher_for_inputs(zoom, ROAD)}


def calibration_data(training):
    rng = torch.Generator().manual_seed(20261299)
    samples = (120, 40, 12, 25, 15, 85)
    return torch.cat([x[draw(separate(y), each, rng)]
                      for (x, y), each in zip(training.values(), samples, strict=True)])


def evaluate(validation, model):
    summary = {}
    for name, (images, labels) in validation.items():
        predicted = int8_scores(images, *model).argmax(1)
        target = labels.numpy()
        correct = predicted == target
        summary.update({name: int(correct.sum()), name+"_n": len(target)})
        for group, category in GROUPS:
            mask = target == category
            summary.update({f"{name}_{group}": int((correct & mask).sum()), f"{name}_{group}_n": int(mask.sum())})
    return summary


def rank(record, reference):
    groups = ("cifar", "cifar102", "stl", "context", "coco", "bdd", "cifar102_truck", "bdd_truck")
    weights = (.12, .30, .055, .105, .055, .225, .07, .07)
    deltas = {name: (record[name]-reference[name])/record[name+"_n"] for name in groups}
    value = sum(weight*deltas[name] for name, weight in zip(groups, weights, strict=True))
    return value + .2*min(deltas[name] for name in ("cifar", "cifar102", "context", "bdd"))


def preservation(logits, expected, actual):
    good = expected.argmax(dim=-1) == actual
    logp = F.log_softmax(logits / 2, dim=-1)
    probability = F.softmax(expected / 12, dim=-1)
    distance = F.kl_div(logp, probability, reduction="none").sum(dim=-1)
    return 4 * (good * distance).mean()


def exported_version(model, start, fraction, calibration):
    copy = deepcopy(model)
    tuned = copy.state_dict()
    mixed = {key: before.lerp(tuned[key], fraction) if before.is_floating_point() else tuned[key]
             for key, before in start.items()}
    copy.load_state_dict(mixed)
    recalibrate_norms(copy, calibration)
    return copy, quantize(copy, calibration)


def fit(name, mode, start, seed, data, development, calibration, zoom, targets, reference, epochs, out):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    sampler = torch.Generator().manual_seed(seed+2)
    model = QuadrantNet(start/"model.pt", include_mean=True).to(memory_format=torch.channels_last)
    initial = deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": .00032},
        {"params": model.head.parameters(), "lr": .00105},
    ], weight_decay=1.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.00008)
    sets = [separate(data[source][1]) for source in DOMAINS[1:]]
    table_rows, best = [], None
    for epoch in range(1, epochs+1):
        model.train()
        for cifar_ids in torch.randperm(len(data["cifar"][1]), generator=rng).split(256):
            ids = [cifar_ids, *(draw(groups, each, sampler) for groups, each in zip(sets, SAMPLE_COUNTS, strict=True))]
            samples = [data[domain][0][index] for domain, index in zip(DOMAINS, ids, strict=True)]
            labels = [data[domain][1][index] for domain, index in zip(DOMAINS, ids, strict=True)]
            bigger = torch.rand(len(ids[-1]), generator=rng) < .25
            samples[-1][bigger] = zoom[ids[-1][bigger]]
            batch = torch.cat(samples)
            reversed_x = torch.rand(len(batch), generator=rng) < .5
            batch[reversed_x] = batch[reversed_x].flip(-1)
            sizes = [len(indices) for indices in ids]
            orientation = reversed_x.long().split(sizes)
            logits = model(batch.contiguous(memory_format=torch.channels_last)).split(sizes)
            loss = sum(weight * F.cross_entropy(estimate, y)
                       for weight, estimate, y in zip(LOSS_WEIGHTS, logits, labels, strict=True))
            if mode == "teachers":
                for i, domain in enumerate(DOMAINS):
                    if domain not in TEACHERS:
                        continue
                    estimate = targets[domain][orientation[i], ids[i]]
                    if domain == "bdd":
                        estimate[bigger] = targets["zoom"][orientation[i][bigger], ids[i][bigger]]
                    loss += LOSS_WEIGHTS[i] * TEACHERS[domain][1] * preservation(logits[i], estimate, labels[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch not in (epochs//2, epochs):
            continue
        for fraction in (.55, 1.):
            student, weights = exported_version(model, initial, fraction, calibration)
            measured = evaluate(development, weights)
            score = rank(measured, reference)
            table_rows.append(dict(start=name, mode=mode, epoch=epoch, fraction=fraction,
                                   chosen_score=score, **measured))
            print(name, mode, epoch, fraction, score, {k: measured[k] for k in DOMAINS}, flush=True)
            if best is None or score > best[0]:
                best = (score, student, weights, table_rows[-1])
    _, selected, weights, best_row = best
    folder = out/f"{name}_{mode}"
    folder.mkdir(exist_ok=True)
    train_x, train_y = data["cifar"]
    export_candidate(folder, selected, *weights, (train_x[:24].numpy(), train_y[:24].numpy()))
    return table_rows, best_row


def data_arguments(parser):
    for name in ("cifar", "stl", "shift-train", "shift-dev", "context-train", "context-dev",
                 "coco-train", "coco-dev", "bdd", "out"):
        parser.add_argument("--"+name, type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_arguments(parser)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--starts", choices=("small", "road"), nargs="+", default=("small", "road"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    training, development, official, zoom = split_data(args)
    targets = supervised_targets(training, official, zoom)
    calibration = calibration_data(training)
    known = [(name, evaluate(development, read_bundle(path)))
             for name, path in (("small", VEHICLE), ("road", RETAIN), ("road_rows", ROAD))]
    reference = {key: max(row[key] for _, row in known) for key in known[0][1]}
    selectors, rows = [], [dict(start=name, mode="original", epoch=0, fraction=0.,
                                chosen_score=rank(row, reference), **row) for name, row in known]
    for name, path, seed in (("small", VEHICLE, 20261361), ("road", RETAIN, 20261362)):
        if name not in args.starts:
            continue
        for mode in ("ordinary", "teachers"):
            trial, selected = fit(name, mode, path, seed, training, development, calibration, zoom, targets,
                                  reference, args.epochs, args.out)
            rows.extend(trial)
            selectors.append(selected)
    table(args.out/"development.csv", rows)
    table(args.out/"selected.csv", selectors)


if __name__ == "__main__":
    main()
