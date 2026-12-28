"""Fine-tune 12×12 classifiers with source guards and truck/cat/dog margins."""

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
from train_cifar_multiview import quantize
from train_cifar_quadrants import QuadrantNet, export_candidate, predict, split_indices
from train_cifar_transfer import pixels, stl_split


RIVALS = torch.tensor([0, 9, 2, 5, 4, 3, 6, 7, 8, 1])
TARGET_LABELS = (1, 3, 5, 9)


def category_indices(labels):
    return {int(label): torch.from_numpy(np.flatnonzero(labels == label))
            for label in np.unique(labels)}


def replace_from_source(batch, labels, use, pool, categories, generator):
    used = torch.zeros_like(use)
    for label, available in categories.items():
        where = (use & (labels == label)).nonzero(as_tuple=True)[0]
        if not len(where):
            continue
        chosen = torch.randint(len(available), (len(where),), generator=generator)
        batch[where] = pool[available[chosen]]
        used[where] = True
    return used


def load_training(args):
    raw, labels = raw_images(args.cifar)
    valid, training = split_indices(len(labels))
    primary = pixels(raw[training], 12)
    primary_labels = torch.from_numpy(labels[training])
    calibration_cifar = pixels(raw[training[:1536]], 12)
    del raw

    shift, shift_labels = raw_images(args.cifar102_train)
    shift = pixels(shift, 12)
    shift_labels = torch.from_numpy(shift_labels)
    rng = np.random.default_rng(args.seed + 3)
    calibration_shift = shift[torch.from_numpy(rng.permutation(len(shift))[:512])]

    stl, stl_labels = raw_images(args.stl)
    stl = pixels(stl, 12)
    stl_train, _ = stl_split(stl_labels)
    stl = stl[torch.from_numpy(stl_train)]
    stl_labels = torch.from_numpy(stl_labels[stl_train])

    with np.load(args.coco_train) as stored:
        coco = pixels(stored["images"].transpose(0, 3, 1, 2), 12)
        coco_labels = torch.from_numpy(stored["labels"])
    calibration = torch.cat((calibration_cifar, calibration_shift, coco[:256]))
    return (primary, primary_labels, shift, shift_labels, stl, stl_labels,
            coco, coco_labels, calibration, valid, labels)


@torch.inference_mode()
def teacher_logits(net, inputs):
    net.eval()
    original = predict(net, inputs.contiguous(memory_format=torch.channels_last))
    mirrored = predict(net, inputs.flip(-1).contiguous(memory_format=torch.channels_last))
    return torch.stack((original, mirrored), dim=1)


def train(args, data):
    primary, labels, shift, shift_labels, stl, stl_labels, coco, coco_labels, calibration, _, _ = data
    torch.manual_seed(args.seed)
    batch_rng = torch.Generator().manual_seed(args.seed)
    source_rng = torch.Generator().manual_seed(args.seed + 1)
    net = QuadrantNet(args.initial if args.initial.is_file() else args.initial / "model.pt",
                      include_mean=True)
    if args.freeze_car:
        net.head.weight[1].requires_grad_(False)
        net.head.bias[1].requires_grad_(False)
    net = net.to(memory_format=torch.channels_last)
    teacher_net = QuadrantNet(args.initial if args.initial.is_file() else args.initial / "model.pt",
                              include_mean=True).to(memory_format=torch.channels_last).eval()
    teacher = teacher_logits(teacher_net, primary)
    del teacher_net

    optimizer = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": .0015},
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .0006},
    ], weight_decay=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.0001)
    shift_categories = category_indices(shift_labels.numpy())
    stl_categories = category_indices(stl_labels.numpy())
    coco_categories = category_indices(coco_labels.numpy())
    class_weights = torch.ones(10)
    class_weights[list(TARGET_LABELS)] = 1.20
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(len(labels), generator=batch_rng)
        for ids in order.split(256):
            target = labels[ids]
            batch = primary[ids].clone()
            draw = torch.rand(len(ids), generator=source_rng)
            from_shift = replace_from_source(batch, target, draw < .25, shift, shift_categories, source_rng)
            from_coco = replace_from_source(batch, target, (draw >= .25) & (draw < .45),
                                            coco, coco_categories, source_rng)
            from_stl = replace_from_source(batch, target, (draw >= .45) & (draw < .55),
                                           stl, stl_categories, source_rng)
            flipped = torch.rand(len(ids), generator=batch_rng) < .5
            batch[flipped] = batch[flipped].flip(-1)
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits, target, weight=class_weights)
            rival = RIVALS[target]
            true = logits.gather(1, target[:, None]).squeeze(1)
            alternative = logits.gather(1, rival[:, None]).squeeze(1)
            margin = F.softplus(alternative - true)
            margin = margin[torch.isin(target, torch.tensor(TARGET_LABELS))].mean()
            loss = loss + .35 * margin
            if args.freeze_car:
                car = target == 1
                if car.any():
                    other = logits.clone()
                    other[:, 1] = -float("inf")
                    car_rival = other.max(dim=1).values
                    car_margin = F.softplus(car_rival - logits[:, 1])
                    loss = loss + 1.5 * car_margin[car].mean()
            retained = ~(from_shift | from_coco | from_stl)
            if retained.any():
                temperature = 2.0
                anchor = F.softmax(teacher[ids[retained], flipped[retained].long()] / temperature, dim=-1)
                distill = F.kl_div(F.log_softmax(logits[retained] / temperature, dim=-1),
                                   anchor, reduction="batchmean")
                loss = loss + .55 * temperature**2 * distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        row = dict(seed=args.seed, epoch=epoch, loss=float(loss.detach()))
        rows.append(row)
        print(json.dumps(row), flush=True)
        if epoch in (args.epochs // 2, args.epochs):
            destination = args.out / f"epoch{epoch}"
            destination.mkdir(parents=True, exist_ok=True)
            parameters, head = quantize(net, calibration)
            export_candidate(destination, net, parameters, head,
                             (primary[:24].numpy(), labels[:24].numpy()))
    table(args.out / "training.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "stl", "coco-train", "initial", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--freeze-car", action="store_true", help="freeze automobile head row and add car margin retention")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = load_training(args)
    train(args, data)


if __name__ == "__main__":
    main()
