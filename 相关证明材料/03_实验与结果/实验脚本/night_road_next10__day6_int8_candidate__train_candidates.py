#!/usr/bin/env python3
"""Train matched ordinary and retained-teacher 12x12 INT8 candidates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
from train_truck_diverse_retained import DRAWS, RETAINED, SOURCES, WEIGHTS, load_base, load_diverse, load_vehicle, prepare_teachers
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate

BASE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
DATA = Path("E:/codexproject")
NIGHT = Path("E:/codexproject/epv32_12x12_night_20261207")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    defaults = {
        "cifar": Path("G:/我的云端硬盘/CIE高校/01_复现数据/CIFAR-10/cifar10-train.parquet"),
        "cifar102-train": DATA / "epv32_cifar102_adaptation_20261205/cifar102_split_train.npz",
        "cifar102-dev": DATA / "epv32_cifar102_adaptation_20261205/cifar102_split_dev.npz",
        "stl": DATA / "epv32_image_20261205/stl10-train-cifar9.npz",
        "coco-train": DATA / "epv32_source_robustness_20261205/coco_train.npz",
        "coco-dev": DATA / "epv32_source_robustness_20261205/coco_dev.npz",
        "coco_new-train": DATA / "epv32_coco_truck_sources_20261205/coco_truck_train.npz",
        "coco_new-dev": DATA / "epv32_coco_truck_sources_20261205/coco_truck_dev.npz",
        "bdd-train": DATA / "epv32_domain_train_20261205/sets/training.npz",
        "bdd-dev": DATA / "epv32_domain_train_20261205/sets/development.npz",
        "visdrone-train": DATA / "epv32_aerial_vehicle_20261205/training/inputs.npz",
        "visdrone-dev": DATA / "epv32_aerial_vehicle_20261205/development/inputs.npz",
        "uavdt-train": DATA / "epv32_oblique_vehicles_20261205/uavdt_train/inputs.npz",
        "uavdt-dev": DATA / "epv32_oblique_vehicles_20261205/uavdt_dev/inputs.npz",
        "drone-train": DATA / "epv32_oblique_vehicles_20261205/drone_train/inputs.npz",
        "mio-train": NIGHT / "mio_train.npz", "mio-dev": NIGHT / "mio_dev.npz",
        "traffic-train": NIGHT / "traffic_train.npz", "traffic-dev": NIGHT / "traffic_dev.npz",
        "base": BASE, "initial": BASE, "car-anchor": BASE, "out": HERE,
    }
    for name, value in defaults.items():
        result.add_argument("--" + name, type=Path, default=value)
    result.add_argument("--seed", type=int, default=20261207)
    result.add_argument("--epochs", type=int, default=3)
    result.add_argument("--steps-per-epoch", type=int, default=40)
    result.add_argument("--threads", type=int, default=6)
    return result


def train_mode(args, training, calibration, mode):
    torch.manual_seed(args.seed)
    generators = {name: torch.Generator().manual_seed(args.seed + i + 1) for i, name in enumerate(SOURCES)}
    net = QuadrantNet(args.initial / "model.pt", include_mean=True)
    anchor = torch.load(args.car_anchor / "model.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        net.head.weight[1].copy_(anchor["head.weight"][1])
        net.head.bias[1].copy_(anchor["head.bias"][1])
    net.backbone.c1.requires_grad_(False)
    net.backbone.b1.requires_grad_(False)
    net = net.to(memory_format=torch.channels_last)
    car_mask = torch.ones(10)
    car_mask[1] = 0
    net.head.weight.register_hook(lambda gradient: gradient * car_mask[:, None])
    net.head.bias.register_hook(lambda gradient: gradient * car_mask)
    net.train()
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    car_weight = net.head.weight[1].detach().clone()
    car_bias = net.head.bias[1].detach().clone()
    base_model = read_bundle(args.base)
    teachers = prepare_teachers(training, base_model) if mode == "teacher" else None
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .00015},
        {"params": net.head.parameters(), "lr": .00040},
    ], weight_decay=.00010)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00004)
    class_weights = torch.ones(10)
    class_weights[1], class_weights[9] = 1.2, 1.4
    calibration = torch.cat(calibration[:2])
    destination = args.out / mode
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for epoch in range(1, args.epochs + 1):
        total_loss = total_kd = 0.
        batches = 0
        for _ in range(args.steps_per_epoch):
            samples, labels, teacher_samples = [], [], []
            for source in SOURCES:
                inputs, target, alternate = training[source]
                count = DRAWS[source]
                if source in ("mio", "traffic"):
                    car_ids = torch.where(target == 1)[0]
                    truck_ids = torch.where(target == 9)[0]
                    half = count // 2
                    ids = torch.cat((
                        car_ids[torch.randint(len(car_ids), (half,), generator=generators[source])],
                        truck_ids[torch.randint(len(truck_ids), (count - half,), generator=generators[source])],
                    ))
                else:
                    ids = torch.randint(len(inputs), (count,), generator=generators[source])
                use_alt = alternate is not None and torch.rand((), generator=generators[source]) < (.5 if source == "mio" else .25)
                chosen = alternate[ids] if use_alt else inputs[ids]
                samples.append(chosen)
                labels.append(target[ids])
                if teachers is not None:
                    teacher_samples.append(teachers[source][1 if use_alt else 0][ids])
            batch = torch.cat(samples)
            target = torch.cat(labels)
            teacher = torch.cat(teacher_samples) if teachers is not None else None
            flipped = torch.rand(len(batch), generator=generators["cifar"]) < .5
            batch[flipped] = batch[flipped].flip(-1)
            if teacher is not None:
                teacher = teacher[torch.arange(len(batch)), flipped.long()]
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            sizes = [DRAWS[source] for source in SOURCES]
            logit_parts = logits.split(sizes)
            label_parts = target.split(sizes)
            teacher_parts = teacher.split(sizes) if teacher is not None else [None] * len(SOURCES)
            parts, kd_parts = [], []
            for source, score, y, expected in zip(SOURCES, logit_parts, label_parts, teacher_parts, strict=True):
                ce = F.cross_entropy(score, y, weight=class_weights)
                if mode == "teacher" and source in RETAINED:
                    kd = F.kl_div(F.log_softmax(score / 2, dim=-1), F.softmax(expected / 2, dim=-1),
                                  reduction="batchmean") * 4
                    parts.append(ce + 1.5 * kd)
                    kd_parts.append(kd)
                else:
                    parts.append(ce)
            total = sum(WEIGHTS[source] * part for source, part in zip(SOURCES, parts, strict=True))
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            total_loss += float(total.detach())
            total_kd += float(torch.stack(kd_parts).mean().detach()) if kd_parts else 0.
            batches += 1
        schedule.step()
        row = dict(mode=mode, seed=args.seed, epoch=epoch, loss=total_loss / batches, kd_loss=total_kd / batches)
        rows.append(row)
        print(json.dumps(row), flush=True)
        with torch.no_grad():
            net.head.weight[1].copy_(car_weight)
            net.head.bias[1].copy_(car_bias)
        parameters_int8, head = quantize(net, calibration)
        export_candidate(destination, net, parameters_int8, head,
                         (training["cifar"][0][:24].numpy(), training["cifar"][1][:24].numpy()))
        with (destination / "training.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return dict(mode=mode, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                final_loss=rows[-1]["loss"], final_kd_loss=rows[-1]["kd_loss"])


def main():
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    training, development, calibration = load_base(args)
    training, development, vehicle_calibration = load_vehicle(args, training, development, [])
    training, development = load_diverse(args, training, development)
    del vehicle_calibration
    summary = {}
    for mode in ("ordinary", "teacher"):
        summary[mode] = train_mode(args, training, calibration, mode)
        (args.out / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
