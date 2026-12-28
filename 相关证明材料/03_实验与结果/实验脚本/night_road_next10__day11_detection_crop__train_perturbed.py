#!/usr/bin/env python3
"""Build train-error crops and train one matched-budget ordinary classifier candidate."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from common import DAY6, HERE, ROOT, WORK, direct_training_view, read_csv, write_csv, write_json
from prepare_dataset_helpers import training_objects
from evaluate_crops import perturb_box

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(DAY6))
from train_cifar_multiview import quantize
from train_cifar_quadrants import QuadrantNet, export_candidate
from train_candidates import parser as base_parser
from train_truck_diverse_retained import DRAWS, SOURCES, WEIGHTS, load_base, load_diverse, load_vehicle


def build_inputs(seed):
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = [row for row in read_csv("E:/codexproject/epv32_yolox_night_20261207/manifest.csv") if row["split"] == "train"]
    residuals = [row for row in read_csv(HERE / "train_detection_targets.csv") if int(row["matched_iou_050"])]
    rng = np.random.default_rng(seed)
    rows = []
    for source in ("mio", "traffic"):
        originals, perturbed, closeups, labels, ids = [], [], [], [], []
        for item in manifest:
            if item["source"] != source:
                continue
            with Image.open(item["image_path"]) as opened:
                photo = opened.convert("RGB")
            with Path(item["label_path"]).open(encoding="utf-8") as stream:
                objects = []
                for object_index, line in enumerate(stream):
                    class_id, cx, cy, w, h = line.split()
                    class_id = int(class_id)
                    if class_id not in (0, 7):
                        continue
                    cx, cy, w, h = map(float, (cx, cy, w, h))
                    box = ((cx-w/2)*photo.width, (cy-h/2)*photo.height, w*photo.width, h*photo.height)
                    objects.append((object_index, class_id, box))
            assert len(objects) == int(item["car"])+int(item["truck"])
            for object_index, class_id, box in objects:
                source_row = residuals[int(rng.integers(len(residuals)))]
                residual = tuple(float(source_row[key]) for key in ("center_dx_over_gt_width", "center_dy_over_gt_height",
                                                                     "log_width_ratio", "log_height_ratio"))
                changed = perturb_box(box, photo.size, residual)
                originals.append(np.asarray(direct_training_view(photo, box)[0], dtype=np.uint8))
                perturbed.append(np.asarray(direct_training_view(photo, changed)[0], dtype=np.uint8))
                if source == "mio":
                    from vehicle_locator import ORDINARY, frame, square, with_context
                    side = min(photo.size)
                    nx = (box[0]-(photo.width-side)/2)/side
                    ny = (box[1]-(photo.height-side)/2)/side
                    nw, nh = box[2]/side, box[3]/side
                    view = square((nx+nw/2, ny+nh/2, max(nw, nh), 1.), 1.35)
                    closeups.append(np.asarray(with_context(photo, view, frame(photo, ORDINARY), 26), dtype=np.uint8))
                label = 1 if class_id == 0 else 9
                labels.append(label)
                target_id = f"{item['source_frame_id']}_O{object_index:03d}"
                ids.append(target_id)
                rows.append(dict(target_id=target_id, source=source, frame_id=item["source_frame_id"], photo=item["photo"],
                    label=label, gt_left=box[0], gt_top=box[1], gt_width=box[2], gt_height=box[3],
                    perturbation_source_target=source_row["target_id"], perturbation_source_iou=source_row["iou"],
                    perturbation_dx_over_gt_width=residual[0], perturbation_dy_over_gt_height=residual[1],
                    perturbation_log_width_ratio=residual[2], perturbation_log_height_ratio=residual[3],
                    perturbed_left=changed[0], perturbed_top=changed[1], perturbed_width=changed[2], perturbed_height=changed[3]))
        path = WORK / f"{source}_train_original_perturbed.npz"
        arrays = dict(original=np.asarray(originals, dtype=np.uint8), perturbed=np.asarray(perturbed, dtype=np.uint8),
                      labels=np.asarray(labels, dtype=np.int64), ids=np.asarray(ids, dtype=np.str_))
        if source == "mio":
            arrays["closeups"] = np.asarray(closeups, dtype=np.uint8)
        np.savez_compressed(path, **arrays)
        print(source, len(labels), int(np.sum(np.asarray(labels) == 1)), int(np.sum(np.asarray(labels) == 9)), flush=True)
    write_csv(HERE / "train_crop_inputs.csv", rows)
    return len(rows)


def train(args):
    torch.set_num_threads(args.threads)
    training, development, calibration = load_base(args)
    training, development, vehicle_calibration = load_vehicle(args, training, development, [])
    del vehicle_calibration
    # Replace only road primary inputs with the original day-6 images. The day-6
    # MIO closeups remain the existing alternate; TrafficNight has no alternate.
    for source in ("mio", "traffic"):
        with np.load(WORK / f"{source}_train_original_perturbed.npz", allow_pickle=False) as stored:
            original = stored["original"].copy()
            labels = stored["labels"].copy()
        # Preserve the existing MIO closeup alternate. TrafficNight has none.
        alternate = None
        if source == "mio":
            with np.load(WORK / f"{source}_train_original_perturbed.npz", allow_pickle=False) as stored:
                from train_truck_diverse_retained import as_pixels
                alternate = as_pixels(stored["closeups"])
        from train_truck_diverse_retained import as_pixels
        training[source] = (as_pixels(original), torch.from_numpy(labels).long(), alternate)
    torch.manual_seed(args.seed)
    generators = {name: torch.Generator().manual_seed(args.seed+i+1) for i, name in enumerate(SOURCES)}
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
    net.head.weight.register_hook(lambda gradient: gradient*car_mask[:, None])
    net.head.bias.register_hook(lambda gradient: gradient*car_mask)
    net.train()
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    car_weight = net.head.weight[1].detach().clone()
    car_bias = net.head.bias[1].detach().clone()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .00015},
        {"params": net.head.parameters(), "lr": .00040}], weight_decay=.00010)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00004)
    class_weights = torch.ones(10)
    class_weights[1], class_weights[9] = 1.2, 1.4
    calibration = torch.cat(calibration[:2])
    perturb_generators = {source: torch.Generator().manual_seed(args.seed+101+i) for i, source in enumerate(("mio", "traffic"))}
    road_perturbed = {}
    for source in ("mio", "traffic"):
        with np.load(WORK / f"{source}_train_original_perturbed.npz", allow_pickle=False) as stored:
            from train_truck_diverse_retained import as_pixels
            road_perturbed[source] = as_pixels(stored["perturbed"])
    destination = HERE / "perturbed"
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    used = Counter()
    for epoch in range(1, args.epochs+1):
        total_loss = 0.
        batches = 0
        for _ in range(args.steps_per_epoch):
            samples, labels = [], []
            for source in SOURCES:
                inputs, target, alternate = training[source]
                count = DRAWS[source]
                if source in ("mio", "traffic"):
                    car_ids = torch.where(target == 1)[0]
                    truck_ids = torch.where(target == 9)[0]
                    half = count//2
                    ids = torch.cat((car_ids[torch.randint(len(car_ids), (half,), generator=generators[source])],
                                     truck_ids[torch.randint(len(truck_ids), (count-half,), generator=generators[source])]))
                else:
                    ids = torch.randint(len(inputs), (count,), generator=generators[source])
                use_alt = alternate is not None and torch.rand((), generator=generators[source]) < (.5 if source == "mio" else .25)
                if source in ("mio", "traffic"):
                    use_perturbed = torch.rand((), generator=perturb_generators[source]) < .5
                else:
                    use_perturbed = False
                if use_alt:
                    chosen = alternate[ids]
                    used[f"{source}/existing_alternate"] += count
                elif use_perturbed:
                    chosen = road_perturbed[source][ids]
                    used[f"{source}/train_error_perturbed"] += count
                else:
                    chosen = inputs[ids]
                    used[f"{source}/original"] += count
                samples.append(chosen)
                labels.append(target[ids])
            batch = torch.cat(samples)
            target = torch.cat(labels)
            flipped = torch.rand(len(batch), generator=generators["cifar"]) < .5
            batch[flipped] = batch[flipped].flip(-1)
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            sizes = [DRAWS[source] for source in SOURCES]
            logit_parts = logits.split(sizes)
            label_parts = target.split(sizes)
            parts = [F.cross_entropy(score, y, weight=class_weights) for score, y in zip(logit_parts, label_parts)]
            total = sum(WEIGHTS[source]*part for source, part in zip(SOURCES, parts))
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            total_loss += float(total.detach())
            batches += 1
        schedule.step()
        row = dict(mode="train_error_perturbed", seed=args.seed, epoch=epoch, loss=total_loss/batches,
                   mio_train_error_draws=used["mio/train_error_perturbed"], traffic_train_error_draws=used["traffic/train_error_perturbed"])
        rows.append(row)
        print(row, flush=True)
        with torch.no_grad():
            net.head.weight[1].copy_(car_weight)
            net.head.bias[1].copy_(car_bias)
        parameters_int8, head = quantize(net, calibration)
        export_candidate(destination, net, parameters_int8, head, (training["cifar"][0][:24].numpy(), training["cifar"][1][:24].numpy()))
        write_csv(destination / "training.csv", rows)
    from common import sha256
    result = dict(mode="train_error_perturbed", seed=args.seed, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
        threads=args.threads, final_loss=rows[-1]["loss"], actual_draw_counts=dict(used),
        fixed=dict(start=BASE_PATH, optimizer="AdamW", backbone_lr=.00015, head_lr=.00040, weight_decay=.00010,
                   schedule="CosineAnnealingLR T_max=epochs eta_min=.00004", class_weights={1: 1.2, 9: 1.4},
                   car_row_frozen=True, first_layer_and_bn_frozen=True, flip_probability=.5,
                   road_perturb_probability=.5, existing_mio_closeup_probability=.5),
        input_sha256={f"{source}_train": sha256(WORK / f"{source}_train_original_perturbed.npz") for source in ("mio", "traffic")},
        source="Matched day-6 ordinary training code; only non-alternate road draws may use a train-measured perturbed crop. Separate generators preserve all day-6 random draws.")
    write_json(destination / "training_summary.json", result)
    print(result, flush=True)


from collections import Counter
BASE_PATH = str(DAY6.parents[3] / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected")


def main():
    parser = base_parser()
    parser.add_argument("--stage", choices=("inputs", "train", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "inputs"):
        build_inputs(args.seed)
    if args.stage in ("all", "train"):
        train(args)


if __name__ == "__main__":
    main()
