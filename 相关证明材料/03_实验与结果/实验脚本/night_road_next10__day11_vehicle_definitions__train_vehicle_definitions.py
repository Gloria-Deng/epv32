#!/usr/bin/env python3
"""Train broad-truck and explicit-truck arms with the existing day-6 ordinary recipe."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from train_truck_diverse_retained import DRAWS, SOURCES, WEIGHTS, load_base, load_diverse, load_vehicle
from train_cifar_multiview import quantize
from train_cifar_quadrants import QuadrantNet, export_candidate

BASE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
DATA = Path("E:/codexproject")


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
        "base": BASE, "initial": BASE, "car-anchor": BASE,
        "work": DATA / "epv32_day11_vehicle_definitions",
    }
    for source in ("mio", "traffic"):
        for arm in ("broad", "explicit"):
            defaults[f"{arm}-{source}-train"] = defaults["work"] / f"{arm}_{source}_train.npz"
            defaults[f"{arm}-{source}-dev"] = defaults["work"] / f"{arm}_{source}_dev.npz"
    for name, value in defaults.items():
        result.add_argument("--" + name, type=Path, default=value)
    result.add_argument("--seed", type=int, default=20261207)
    result.add_argument("--epochs", type=int, default=3)
    result.add_argument("--steps-per-epoch", type=int, default=40)
    result.add_argument("--threads", type=int, default=6)
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_arm(args, training, calibration, arm):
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
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .00015},
        {"params": net.head.parameters(), "lr": .00040},
    ], weight_decay=.00010)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00004)
    class_weights = torch.ones(10)
    class_weights[1], class_weights[9] = 1.2, 1.4
    calibration = torch.cat(calibration[:2])
    destination = args.work / "training" / arm
    destination.mkdir(parents=True, exist_ok=True)
    road_ids = {}
    for source in ("mio", "traffic"):
        with np.load(getattr(args, f"{arm}_{source}_train"), allow_pickle=False) as stored:
            road_ids[source] = stored["ids"].copy()
    rows, draws = [], []
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.
        batches = 0
        for _ in range(args.steps_per_epoch):
            samples, labels, selections = [], [], {}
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
                selected = target[ids]
                selections[source] = dict(count=count, car=int((selected == 1).sum()), truck=int((selected == 9).sum()),
                                          alternate_view=bool(use_alt),
                                          annotation_ids=road_ids[source][ids.numpy()].tolist() if source in road_ids else [])
            batch = torch.cat(samples)
            target = torch.cat(labels)
            flipped = torch.rand(len(batch), generator=generators["cifar"]) < .5
            batch[flipped] = batch[flipped].flip(-1)
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            sizes = [DRAWS[source] for source in SOURCES]
            logit_parts = logits.split(sizes)
            label_parts = target.split(sizes)
            total = sum(WEIGHTS[source] * F.cross_entropy(score, y, weight=class_weights)
                        for source, score, y in zip(SOURCES, logit_parts, label_parts, strict=True))
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            total_loss += float(total.detach())
            batches += 1
            global_step += 1
            draws.append(dict(arm=arm, step=global_step, epoch=epoch, flipped=int(flipped.sum()), sources=selections))
        schedule.step()
        row = dict(arm=arm, seed=args.seed, epoch=epoch, steps=args.steps_per_epoch, loss=total_loss / batches)
        rows.append(row)
        print(json.dumps(row), flush=True)
        parameters_int8, head = quantize(net, calibration)
        export_candidate(destination, net, parameters_int8, head,
                         (training["cifar"][0][:24].numpy(), training["cifar"][1][:24].numpy()))
    model_path = HERE / "models" / arm
    if model_path.exists():
        shutil.rmtree(model_path)
    shutil.copytree(destination, model_path)
    with (HERE / f"training_loss_{arm}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / f"training_draws_{arm}.jsonl").open("w", encoding="utf-8") as stream:
        for draw in draws:
            stream.write(json.dumps(draw, ensure_ascii=False) + "\n")
    return dict(arm=arm, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, total_steps=global_step,
                final_loss=rows[-1]["loss"], epoch_losses=rows,
                trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                automobile_head_row_unchanged=bool(torch.equal(net.head.weight[1], car_weight) and torch.equal(net.head.bias[1], car_bias)),
                model_files={name: sha256(model_path / name) for name in ("model.pt", "cifar_int8.h", "cifar_quadrants.npz")},
                drawn_samples_per_step={source: DRAWS[source] for source in SOURCES},
                source_loss_weights={source: WEIGHTS[source] for source in SOURCES},
                actual_road_class_counts_per_step={source: dict(car=16, truck=16) for source in ("mio", "traffic")},
                actual_steps_checked=len(draws))


def main():
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    summary = dict(seed=args.seed, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                   torch_version=torch.__version__, device="cpu", threads=args.threads,
                   initial=BASE.name, initial_model_sha256=sha256(args.initial / "model.pt"),
                   initial_definition_sha256=sha256(args.initial / "cifar_int8.h"),
                   recipe="day6 ordinary fine-tuning: freeze first convolution/BN and automobile head row; AdamW; cosine schedule; no teacher",
                   trainable_scope="second convolution, its BatchNorm, and non-automobile classifier rows",
                   road_draws_per_step={"mio": 32, "traffic": 32}, road_class_balance="16 automobile + 16 truck per source per step",
                   excluded_duplicate_photos=13, framing="pixel_training_1p24", input_resolution=12,
                   arms={})
    training, _, calibration = load_base(args)
    training, _, _ = load_vehicle(args, training, {}, [])
    for arm in ("broad", "explicit"):
        for source in ("mio", "traffic"):
            train_path = getattr(args, f"{arm}_{source}_train")
            dev_path = getattr(args, f"{arm}_{source}_dev")
            with np.load(train_path, allow_pickle=False) as stored:
                from train_truck_diverse_retained import as_pixels
                training[source] = (as_pixels(stored["images"]), torch.from_numpy(stored["labels"]).long(), None)
            if not dev_path.is_file():
                raise FileNotFoundError(dev_path)
        summary["arms"][arm] = train_arm(args, training, calibration, arm)
        summary["arms"][arm]["road_training_inputs"] = {}
        for source in ("mio", "traffic"):
            path = getattr(args, f"{arm}_{source}_train")
            with np.load(path, allow_pickle=False) as stored:
                summary["arms"][arm]["road_training_inputs"][source] = dict(
                    samples=len(stored["labels"]), car=int((stored["labels"] == 1).sum()),
                    truck=int((stored["labels"] == 9).sum()), sha256=sha256(path))
        (HERE / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
