"""Train 12×12 classifiers on expanded independent truck sources."""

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

from diagnose_cifar_transfer import raw_images, table
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores, split_indices
from train_cifar_transfer import pixels, stl_split


BASE_SOURCES = ("cifar", "cifar102", "stl", "coco")
NEW_SOURCES = ("coco_new", "bdd", "visdrone", "uavdt")
AUX_SOURCES = ("drone",)
SOURCES = (*BASE_SOURCES, *NEW_SOURCES, *AUX_SOURCES)
DRAW_COUNTS = {
    "cifar": 132, "cifar102": 24, "stl": 12, "coco": 12,
    "coco_new": 20, "bdd": 20, "visdrone": 16, "uavdt": 12, "drone": 8,
}
LOSS_WEIGHTS = {
    "cifar": 1.0, "cifar102": 1.0, "stl": .5, "coco": .5,
    "coco_new": 1.5, "bdd": 1.2, "visdrone": 1.0, "uavdt": 1.0, "drone": 1.0,
}


def load_npz(path, primary="images", alternate=None):
    with np.load(path) as stored:
        images = stored[primary]
        labels = stored["labels"]
        second = stored[alternate] if alternate and alternate in stored.files else None
    return images, labels, second


def as_pixels(images):
    array = np.asarray(images)
    if array.shape[1] == 3:
        return pixels(array, 12)
    return pixels(array.transpose(0, 3, 1, 2), 12)


def load_base(args):
    raw, labels = raw_images(args.cifar)
    valid, training = split_indices(len(labels))
    cifar = as_pixels(raw[training])
    cifar_dev = as_pixels(raw[valid])
    calibration_cifar = cifar[:1536]
    del raw
    shift, shift_labels, _ = load_npz(args.cifar102_train)
    shift_dev, shift_dev_labels, _ = load_npz(args.cifar102_dev)
    stl, stl_labels, _ = load_npz(args.stl)
    stl_train, stl_dev = stl_split(stl_labels)
    coco, coco_labels, _ = load_npz(args.coco_train)
    coco_dev, coco_dev_labels, _ = load_npz(args.coco_dev)
    training = {
        "cifar": (cifar, torch.from_numpy(labels[training]).long(), None),
        "cifar102": (as_pixels(shift), torch.from_numpy(shift_labels).long(), None),
        "stl": (as_pixels(stl[stl_train]), torch.from_numpy(stl_labels[stl_train]).long(), None),
        "coco": (as_pixels(coco), torch.from_numpy(coco_labels).long(), None),
    }
    development = {
        "cifar": (cifar_dev, torch.from_numpy(labels[valid]).long()),
        "cifar102": (as_pixels(shift_dev), torch.from_numpy(shift_dev_labels).long()),
        "stl": (as_pixels(stl[stl_dev]), torch.from_numpy(stl_labels[stl_dev]).long()),
        "coco": (as_pixels(coco_dev), torch.from_numpy(coco_dev_labels).long()),
    }
    calibration = [calibration_cifar, as_pixels(shift[:512]), as_pixels(stl[stl_train[:256]]), as_pixels(coco[:256])]
    return training, development, calibration


def optional_pixels(images):
    return as_pixels(images) if images is not None else None


def load_vehicle(args, training, development, calibration):
    coco_new, coco_new_labels, coco_new_close = load_npz(args.coco_new_train, "images", "closeups")
    coco_new_dev, coco_new_dev_labels, _ = load_npz(args.coco_new_dev)
    bdd, bdd_labels, bdd_close = load_npz(args.bdd_train, "images", "closeups")
    bdd_dev, bdd_dev_labels, _ = load_npz(args.bdd_dev)
    vis, vis_labels, vis_jitter = load_npz(args.visdrone_train, "marked", "jitter")
    vis_dev, vis_dev_labels, _ = load_npz(args.visdrone_dev, "marked")
    uavdt, uavdt_labels, uavdt_jitter = load_npz(args.uavdt_train, "marked", "jitter")
    with (args.uavdt_train.parent / "photos.csv").open(encoding="utf-8-sig", newline="") as file:
        uavdt_rows = list(csv.DictReader(file))
    keep = np.asarray([not row["group"].startswith("M13") for row in uavdt_rows])
    if len(keep) != len(uavdt):
        raise ValueError("UAVDT manifest and image counts differ")
    uavdt, uavdt_labels, uavdt_jitter = uavdt[keep], uavdt_labels[keep], uavdt_jitter[keep]
    uavdt_dev, uavdt_dev_labels, _ = load_npz(args.uavdt_dev, "marked")
    drone, drone_labels, drone_jitter = load_npz(args.drone_train, "marked", "jitter")
    training.update({
        "coco_new": (as_pixels(coco_new), torch.from_numpy(coco_new_labels).long(), optional_pixels(coco_new_close)),
        "bdd": (as_pixels(bdd), torch.from_numpy(bdd_labels).long(), as_pixels(bdd_close)),
        "visdrone": (as_pixels(vis), torch.from_numpy(vis_labels).long(), as_pixels(vis_jitter)),
        "uavdt": (as_pixels(uavdt), torch.from_numpy(uavdt_labels).long(), as_pixels(uavdt_jitter)),
        "drone": (as_pixels(drone), torch.from_numpy(drone_labels).long(), as_pixels(drone_jitter)),
    })
    development.update({
        "coco_new": (as_pixels(coco_new_dev), torch.from_numpy(coco_new_dev_labels).long()),
        "bdd": (as_pixels(bdd_dev), torch.from_numpy(bdd_dev_labels).long()),
        "visdrone": (as_pixels(vis_dev), torch.from_numpy(vis_dev_labels).long()),
        "uavdt": (as_pixels(uavdt_dev), torch.from_numpy(uavdt_dev_labels).long()),
    })
    calibration.extend((as_pixels(coco_new[:256]), as_pixels(bdd[:256]), as_pixels(vis[:128]),
                        as_pixels(uavdt[:96]), as_pixels(drone[:96])))
    return training, development, calibration


@torch.inference_mode()
def teacher_views(inputs, alternate, model):
    def one(x):
        raw = torch.from_numpy(int8_scores(x, *model).astype(np.float32))
        flip = torch.from_numpy(int8_scores(x.flip(-1), *model).astype(np.float32))
        return torch.stack((raw, flip), dim=1)
    first = one(inputs)
    second = one(alternate) if alternate is not None else first
    return first, second


def prepare_teachers(training, model):
    teachers = {}
    for source, (inputs, _, alternate) in training.items():
        teachers[source] = teacher_views(inputs, alternate, model)
        print("teacher", source, tuple(inputs.shape), flush=True)
    return teachers


def train(args, training, development, calibration):
    torch.manual_seed(args.seed)
    generators = {name: torch.Generator().manual_seed(args.seed + i + 1) for i, name in enumerate(SOURCES)}
    net = QuadrantNet(args.initial if args.initial.is_file() else args.initial / "model.pt", include_mean=True)
    if args.car_anchor:
        anchor = torch.load(args.car_anchor / "model.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            net.head.weight[1].copy_(anchor["head.weight"][1])
            net.head.bias[1].copy_(anchor["head.bias"][1])
    if args.freeze_first:
        net.backbone.c1.requires_grad_(False)
        net.backbone.b1.requires_grad_(False)
    car_mask = torch.ones(10)
    car_mask[1] = 0
    net.head.weight.register_hook(lambda gradient: gradient * car_mask[:, None])
    net.head.bias.register_hook(lambda gradient: gradient * car_mask)
    net = net.to(memory_format=torch.channels_last)
    car_weight = net.head.weight[1].detach().clone()
    car_bias = net.head.bias[1].detach().clone()
    base_model = read_bundle(args.base)
    teachers = prepare_teachers(training, base_model)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": args.backbone_lr},
        {"params": net.head.parameters(), "lr": args.head_lr},
    ], weight_decay=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00008)
    class_weights = torch.ones(10)
    class_weights[1], class_weights[9] = 1.3, 1.5
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    calibration = torch.cat(calibration)
    for epoch in range(1, args.epochs + 1):
        net.train()
        total_loss = 0.
        batches = 0
        for _ in range(args.steps_per_epoch):
            samples, labels, targets, source_tags = [], [], [], []
            for source in SOURCES:
                inputs, target, alternate = training[source]
                count = DRAW_COUNTS[source]
                if source in (*NEW_SOURCES, *AUX_SOURCES):
                    car_ids = torch.where(target == 1)[0]
                    truck_ids = torch.where(target == 9)[0]
                    half = count // 2
                    ids = torch.cat((
                        car_ids[torch.randint(len(car_ids), (half,), generator=generators[source])],
                        truck_ids[torch.randint(len(truck_ids), (count-half,), generator=generators[source])],
                    ))
                else:
                    ids = torch.randint(len(inputs), (count,), generator=generators[source])
                use_alt = alternate is not None and torch.rand((), generator=generators[source]) < (.5 if source in ("visdrone", "uavdt") else .25)
                chosen = alternate[ids] if use_alt else inputs[ids]
                teacher = teachers[source][1 if use_alt else 0][ids]
                samples.append(chosen)
                labels.append(target[ids])
                targets.append(teacher)
                source_tags.extend([source] * count)
            batch = torch.cat(samples)
            target = torch.cat(labels)
            teacher = torch.cat(targets)
            flipped = torch.rand(len(batch), generator=generators["cifar"]) < .5
            batch[flipped] = batch[flipped].flip(-1)
            teacher = teacher[torch.arange(len(batch)), flipped.long()]
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            per_sample = F.cross_entropy(logits, target, weight=class_weights, reduction="none")
            weights = torch.tensor([LOSS_WEIGHTS[source] for source in source_tags])
            loss = (per_sample * weights).sum() / weights.sum()
            temperature = 2.
            loss = loss + args.kd_weight * temperature**2 * F.kl_div(
                F.log_softmax(logits / temperature, dim=-1), F.softmax(teacher / temperature, dim=-1),
                reduction="batchmean")
            car = target == 1
            if car.any():
                other = logits.clone()
                other[:, 1] = -float("inf")
                loss = loss + args.car_weight * F.softplus(other.max(dim=1).values - logits[:, 1])[car].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            total_loss += float(loss.detach())
            batches += 1
        schedule.step()
        row = dict(seed=args.seed, epoch=epoch, loss=total_loss / batches)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if epoch in (args.epochs // 2, args.epochs):
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            destination = args.out / f"epoch{epoch}"
            destination.mkdir(parents=True, exist_ok=True)
            parameters, head = quantize(net, calibration)
            export_candidate(destination, net, parameters, head,
                             (training["cifar"][0][:24].numpy(), training["cifar"][1][:24].numpy()))
    table(args.out / "training.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "coco_new-train", "coco_new-dev", "bdd-train", "bdd-dev", "visdrone-train", "visdrone-dev",
                 "uavdt-train", "uavdt-dev", "drone-train", "base", "initial", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--car-anchor", type=Path, help="copy and freeze this model's automobile head row")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=180)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--backbone-lr", type=float, default=.00040)
    parser.add_argument("--head-lr", type=float, default=.0010)
    parser.add_argument("--kd-weight", type=float, default=.45)
    parser.add_argument("--car-weight", type=float, default=1.0)
    parser.add_argument("--freeze-first", action="store_true", help="freeze first convolution and its batch norm")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    training, development, calibration = load_base(args)
    training, development, calibration = load_vehicle(args, training, development, calibration)
    train(args, training, development, calibration)


if __name__ == "__main__":
    main()
