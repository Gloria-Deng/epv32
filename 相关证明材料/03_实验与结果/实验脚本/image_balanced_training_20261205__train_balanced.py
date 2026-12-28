"""Compare ordinary updates with small-image and road gradients protected."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_domain_train_20261205"))
from train_domains import (DOMAINS, RELEASE, VEHICLE, calibration_data, data_arguments, draw, evaluate,
                           preservation, separate, split_data, teacher_for_inputs)
from diagnose_cifar_transfer import table
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate


ROAD = BENCH/"image_domain_train_20261205"/"weights"/"small_ordinary"
WEIGHTS = (.31, .40, .055, .055, .04, .14)
NORMALS = ("cifar102", "bdd")


def training_targets(data, original, zoom):
    official = teacher_for_inputs(original, RELEASE, balanced=True)
    small = teacher_for_inputs(data["cifar102"][0], VEHICLE)
    small_road = teacher_for_inputs(data["cifar102"][0], ROAD)
    road = teacher_for_inputs(data["bdd"][0], ROAD)
    road_small = teacher_for_inputs(data["bdd"][0], VEHICLE)
    teachers = {"cifar": official, "cifar102": small, "bdd": road, "zoom": teacher_for_inputs(zoom, ROAD)}
    hard = {}
    for source, first, second in (("cifar102", small, small_road), ("bdd", road, road_small)):
        y = data[source][1]
        values = first[0].topk(2, dim=1).values
        accepted = (first[0].argmax(1) == y) & (((values[:, 0]-values[:, 1]) <= 7) | (second[0].argmax(1) != y))
        choices = [rows[accepted[rows]] for rows in separate(y)]
        hard[source] = [drop if len(drop) else all_rows
                        for drop, all_rows in zip(choices, separate(y), strict=True)]
        print(source, int(accepted.sum()), "protected training examples", flush=True)
    return teachers, hard


def freeze_normalization(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()


def flatten(tensors):
    return torch.cat([item.reshape(-1) for item in tensors])


def apply_step(parameters, position):
    offset = 0
    for parameter in parameters:
        end = offset+parameter.numel()
        parameter.copy_(position[offset:end].reshape_as(parameter))
        offset = end


def projection(change, first, second):
    """Project the proposed parameter step onto the two loss half-spaces."""
    step = change.double()
    unit = [row.double() / row.double().norm().clamp_min(1e-20) for row in (first, second)]
    a, b = (float(torch.dot(step, row)) for row in unit)
    if max(a, b) <= 0:
        return change, (a, b), 0.
    cross = float(torch.dot(*unit))
    p, q = max(a, 0.), max(b, 0.)
    if a > 0 and b-cross*a <= 0:
        recovered = step-p*unit[0]
    elif b > 0 and a-cross*b <= 0:
        recovered = step-q*unit[1]
    elif 1-cross*cross > 1e-12:
        scale = 1-cross*cross
        recovered = step-((a-cross*b)/scale)*unit[0]-((b-cross*a)/scale)*unit[1]
    else:
        recovered = step-a*unit[0]
    return recovered.to(change.dtype), (a, b), float((step-recovered).norm())


def rank(summary, targets):
    small = (summary["cifar102"]-targets["cifar102"])/summary["cifar102_n"]
    road = (summary["bdd"]-targets["bdd"])/summary["bdd_n"]
    cifar = (summary["cifar"]-targets["cifar"])/summary["cifar_n"]
    trucks = (summary["cifar102_truck"]-targets["cifar102_truck"])/summary["cifar102_truck_n"]
    return min(small, road)+.30*small+.20*road+.13*cifar+.10*trucks


def configure_batch(cifar_ids, data, pools, hard, zoom, rng, sampler):
    selected = (
        cifar_ids,
        torch.cat((draw(pools["cifar102"], 7, sampler), draw(hard["cifar102"], 5, sampler))),
        draw(pools["stl"], 5, sampler), draw(pools["context"], 10, sampler),
        draw(pools["coco"], 6, sampler),
        torch.cat((draw(pools["bdd"], 25, sampler), draw(hard["bdd"], 11, sampler))),
    )
    x = [data[src][0][ids] for src, ids in zip(DOMAINS, selected, strict=True)]
    y = [data[src][1][ids] for src, ids in zip(DOMAINS, selected, strict=True)]
    close = torch.rand(len(selected[-1]), generator=rng) < .22
    x[-1][close] = zoom[selected[-1][close]]
    batch = torch.cat(x)
    reversed_input = torch.rand(len(batch), generator=rng) < .5
    batch[reversed_input] = batch[reversed_input].flip(-1)
    sizes = [len(t) for t in selected]
    orientation = reversed_input.long().split(sizes)
    return batch.contiguous(memory_format=torch.channels_last), y, selected, sizes, orientation, close


def costs(predicted, y, selected, orientation, close, teachers):
    parts = [F.cross_entropy(scores, labels) for scores, labels in zip(predicted, y, strict=True)]
    for domain, strength in (("cifar", .65), ("cifar102", .85), ("bdd", .60)):
        i = DOMAINS.index(domain)
        expected = teachers[domain][orientation[i], selected[i]]
        if domain == "bdd":
            expected[close] = teachers["zoom"][orientation[i][close], selected[i][close]]
        parts[i] = parts[i] + strength*preservation(predicted[i], expected, y[i])
    return parts


def export_version(model, initial, amount, calibration):
    combined = deepcopy(model)
    tuned = combined.state_dict()
    combined.load_state_dict({name: value.lerp(tuned[name], amount) if value.is_floating_point() else tuned[name]
                              for name, value in initial.items()})
    return combined, quantize(combined, calibration)


def fit(start_name, start, mode, seed, training, development, calibration, zoom, teachers, hard, targets, args):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    sampler = torch.Generator().manual_seed(seed+2)
    model = QuadrantNet(start/"model.pt", include_mean=True).to(memory_format=torch.channels_last)
    initial = deepcopy(model.state_dict())
    conv = [p for p in model.backbone.parameters() if p.requires_grad]
    head = list(model.head.parameters())
    parameters = conv+head
    optimizer = torch.optim.AdamW([{"params": conv, "lr": .00029}, {"params": head, "lr": .00095}],
                                  weight_decay=1.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00006)
    pools = {domain: separate(training[domain][1]) for domain in DOMAINS[1:]}
    scores, steps, best = [], [], None
    for epoch in range(1, args.epochs+1):
        freeze_normalization(model)
        touched = [0, 0]
        batches, corrected, adjustment, raw_length, max_deficit = 0, 0, 0., 0., 0.
        for base_ids in torch.randperm(len(training["cifar"][1]), generator=rng).split(256):
            x, y, ids, sizes, orientations, close = configure_batch(base_ids, training, pools, hard, zoom, rng, sampler)
            parts = costs(model(x).split(sizes), y, ids, orientations, close, teachers)
            total = sum(weight*term for weight, term in zip(WEIGHTS, parts, strict=True))
            if mode == "projected":
                anchors = [flatten(torch.autograd.grad(parts[DOMAINS.index(name)], parameters, retain_graph=True))
                           for name in NORMALS]
                before = flatten(parameters).detach()
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            if mode == "projected":
                with torch.no_grad():
                    raw = flatten(parameters)-before
                    step, conflict, length = projection(raw, *anchors)
                    if length:
                        apply_step(parameters, before+step)
                    for i, dot in enumerate(conflict):
                        touched[i] += int(dot > 0.)
                    after = flatten(parameters)-before
                    bad = max(float(torch.dot(after,g) / g.norm().clamp_min(1e-20)) for g in anchors)
                    max_deficit = max(max_deficit, bad)
                    adjustment += length
                    raw_length += float(raw.norm())
                    corrected += int(length > 0.)
            batches += 1
        schedule.step()
        steps.append(dict(start=start_name, mode=mode, epoch=epoch, batches=batches, corrected=corrected,
                          cifar102_conflicts=touched[0], road_conflicts=touched[1], norm_correction=adjustment,
                          raw_norm=raw_length, max_positive_step=max_deficit))
        for fraction in (.65, 1.):
            net, weights = export_version(model, initial, fraction, calibration)
            result = evaluate(development, weights)
            value = rank(result, targets)
            row = dict(start=start_name, mode=mode, epoch=epoch, fraction=fraction, selection=value, **result)
            scores.append(row)
            print(start_name, mode, epoch, fraction, "development",
                  [result[name] for name in ("cifar","cifar102","bdd","bdd_truck")],
                  "score", round(value, 5), "projected batches", corrected, flush=True)
            if best is None or value > best[0]:
                best = (value, net, weights, row)
    _, net, weights, row = best
    destination = args.out/f"{start_name}_{mode}"
    destination.mkdir(exist_ok=True)
    x, y = training["cifar"]
    export_candidate(destination, net, *weights, (x[:24].numpy(), y[:24].numpy()))
    return scores, steps, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_arguments(parser)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    train, dev, official, zoom = split_data(args)
    teachers, hard = training_targets(train, official, zoom)
    calibration = calibration_data(train)
    old = {name: evaluate(dev, read_bundle(path)) for name, path in (("small", VEHICLE), ("road", ROAD))}
    targets = {**old["small"], "bdd": old["road"]["bdd"]}
    rows = [dict(start=name, mode="original", epoch=0, fraction=0., selection=rank(result, targets), **result)
            for name, result in old.items()]
    steps, selected = [], []
    for name, path, seed in (("small", VEHICLE, 20261411), ("road", ROAD, 20261412)):
        for mode in ("ordinary","projected"):
            candidates, update_statistics, choice = fit(name, path, mode, seed, train, dev, calibration,
                                                         zoom, teachers, hard, targets, args)
            rows.extend(candidates)
            steps.extend(update_statistics)
            selected.append(choice)
    table(args.out/"development.csv", rows)
    table(args.out/"updates.csv", steps)
    table(args.out/"selected.csv", selected)


if __name__ == "__main__":
    main()
