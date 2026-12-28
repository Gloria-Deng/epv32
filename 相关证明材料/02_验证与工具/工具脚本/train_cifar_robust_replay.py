"""Train replay candidates or compare single-pass classifiers at two image sizes."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cifar_pixels import area_pixels
from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import margins
from eval_cifar_image_transfer import DENOMINATOR, training_scale
from train_cifar_multiview import RELEASE, RELEASE_MARGIN, quantize, read_bundle
from train_cifar_quadrants import ROOT, QuadrantNet, export_candidate, int8_scores, predict, split_indices
from train_cifar_transfer import pixels, stl_split


MIXED = ROOT / "03_实验与结果/results/bench/image_conv2_20261205/replay_model"
NAMES = ("cifar", "stl", "coco")
GAINS = (.375, .5, .625, .75)


def replay_scores(validation, model):
    return [int8_scores(x, *model).astype(np.int32) for x, _, _, _ in validation]


def compare(validation, name, replay, numerator):
    result = {"candidate": name, "numerator": numerator}
    for domain, (_, labels, first, selected), scores in zip(NAMES, validation, replay, strict=True):
        predictions = combine(first, selected, scores, numerator)
        result[domain] = int((predictions == labels).sum())
        for label in (1, 3, 5, 9):
            take = labels == label
            result[f"{domain}_{label}"] = int((predictions[take] == labels[take]).sum())
    return result


def combine(first, selected, scores, numerator):
    final = first.copy()
    final[selected] += (scores * numerator + DENOMINATOR // 2) >> 16
    return final.argmax(1)


def foreground_views(source, generator, size):
    images, labels, masks, backgrounds = (source[key] for key in
                                          ("images", "labels", "masks", "clean_backgrounds"))
    chosen = generator.random(len(labels)) < .65
    other = generator.integers(len(labels) - 1, size=len(labels))
    other += other >= np.arange(len(labels))
    foreground = images.astype(np.float32)
    background = backgrounds[other].astype(np.float32)
    alpha = np.where(masks[..., None], 1., .12).astype(np.float32)
    foreground[chosen] = (foreground * alpha + background * (1-alpha))[chosen]
    return pixels(foreground.round().astype(np.uint8).transpose(0, 3, 1, 2), size)


def indices_by_class(labels):
    return {int(k): torch.from_numpy(np.flatnonzero(labels == k)) for k in np.unique(labels)}


def replace_images(batch, target, use_source, pool, categories, generator):
    used = torch.zeros_like(use_source)
    for category, available in categories.items():
        where = (use_source & (target == category)).nonzero(as_tuple=True)[0]
        choices = torch.randint(len(available), (len(where),), generator=generator)
        batch[where] = pool[available[choices]]
        used[where] = True
    return used


def prepare_validation(datasets, release):
    result = []
    for inputs, labels in datasets:
        first = int8_scores(inputs, *release).astype(np.int32)
        chosen = margins(first) <= RELEASE_MARGIN
        result.append((inputs[chosen].flip(-1), labels, first, chosen))
    return result


def measure_single(model, validation, name, size):
    result = dict(candidate=name, size=size)
    names = (*NAMES, "cifar102") if len(validation) > len(NAMES) else NAMES
    for domain, (x, labels) in zip(names, validation, strict=True):
        correct = int8_scores(x, *model).argmax(1) == labels
        result[domain] = int(correct.sum())
        for label in (1, 3, 5, 9):
            result[f"{domain}_{label}"] = int(correct[labels == label].sum())
    return result


def train(args, primary, labels, stl, stl_labels, coco, anchor, calibration, validation, scale,
          extra_source):
    torch.manual_seed(args.seed)
    batch_rng = torch.Generator().manual_seed(args.seed)
    source_rng = torch.Generator().manual_seed(args.seed + 1)
    background_rng = np.random.default_rng(args.seed + 2)
    categories = indices_by_class(coco["labels"]), indices_by_class(stl_labels)
    source_cap = .30 if extra_source is not None else 0.
    if extra_source is not None:
        extra_pixels, extra_labels = extra_source
        extra_categories = indices_by_class(extra_labels)
    size = args.single_size or 10
    original = pixels(coco["images"].transpose(0, 3, 1, 2), size)
    rivals = torch.tensor([0, 9, 2, 5, 4, 3, 6, 7, 8, 1])
    net = QuadrantNet(args.initial, include_mean=True).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": .0015},
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .0006},
    ], weight_decay=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.0001)
    rows = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        coco_pixels = foreground_views(coco, background_rng, size) if args.swap_background else original
        for ids in torch.randperm(len(labels), generator=batch_rng).split(256):
            target = labels[ids]
            batch = primary[ids].clone()
            draw = torch.rand(len(ids), generator=source_rng)
            if extra_source is not None:
                from_extra = replace_images(batch, target, draw < source_cap,
                                            extra_pixels, extra_categories, source_rng)
            else:
                from_extra = torch.zeros_like(draw, dtype=torch.bool)
            coco_draw = (draw >= source_cap) & (draw < source_cap + .21)
            from_coco = replace_images(batch, target, coco_draw, coco_pixels, categories[0], source_rng)
            from_stl = replace_images(batch, target, (draw >= source_cap + .21) & (draw < source_cap + .38),
                                      stl, categories[1], source_rng)
            flipped = torch.rand(len(ids), generator=batch_rng) < .5
            batch[flipped] = batch[flipped].flip(-1)
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            alternative = rivals[target]
            separation = F.softplus(logits.gather(1, alternative[:, None]) - logits.gather(1, target[:, None]))
            retained = ~(from_coco | from_stl | from_extra)
            loss = F.cross_entropy(logits, target) + .27 * (separation[:, 0] * (target != alternative)).mean()
            loss += .85 * F.kl_div(F.log_softmax(logits[retained]/2, dim=-1),
                                   anchor[ids[retained], flipped[retained].long()], reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        print("Epoch", epoch, flush=True)
        if epoch not in (args.epochs // 2, args.epochs):
            continue
        directory = args.out / f"epoch{epoch}"
        directory.mkdir(exist_ok=True)
        parameters, head = quantize(net, calibration)
        export_candidate(directory, net, parameters, head, (primary[:24].numpy(), labels[:24].numpy()))
        if args.single_size:
            row = measure_single((parameters, head), validation, directory.name, size)
            rows.append(row)
            print(row, flush=True)
            continue
        relative = training_scale(directory, calibration) / scale
        replay = replay_scores(validation, (parameters, head))
        for gain in GAINS:
            numerator = round(relative * gain * DENOMINATOR)
            row = compare(validation, directory.name, replay, numerator)
            row["gain"] = gain
            row["release_scale"] = scale
            row["candidate_scale"] = relative * scale
            rows.append(row)
            print(row, flush=True)
    table(args.out / "candidates.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "stl", "coco-train", "coco-dev", "initial", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--swap-background", action="store_true")
    parser.add_argument("--single-size", type=int, choices=(10, 12), help="evaluate single-pass integer results")
    parser.add_argument("--cifar102-dev", type=Path, help="development portion of the CIFAR-10.2 train file")
    parser.add_argument("--cifar102-train", type=Path, help="use this source in place of extra CIFAR-10 draws")
    args = parser.parse_args()
    if args.cifar102_train and not args.cifar102_dev:
        parser.error("--cifar102-train requires its matching --cifar102-dev")
    if args.cifar102_dev and not args.single_size:
        parser.error("--cifar102-dev applies to a single-pass comparison")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    raw, labels = raw_images(args.train)
    valid, training = split_indices(len(labels))
    size = args.single_size or 10
    scale = None
    if not args.single_size:
        formal_calibration = torch.from_numpy(area_pixels(raw[training[:2048]], 10) / 127.5 - 1)
        scale = training_scale(RELEASE, formal_calibration)
    cifar = pixels(raw, size)
    primary = cifar[training]
    teacher_images = primary if size == 10 else pixels(raw[training], 10)
    del raw
    stl, stl_labels = raw_images(args.stl)
    stl = pixels(stl, size)
    stl_train, stl_dev = stl_split(stl_labels)
    with np.load(args.coco_train) as content:
        coco = {key: content[key] for key in content.files}
    coco_dev, coco_dev_labels = raw_images(args.coco_dev)
    datasets = ((cifar[valid], labels[valid]), (stl[stl_dev], stl_labels[stl_dev]),
                (pixels(coco_dev, size), coco_dev_labels))
    extra_source = None
    if args.cifar102_dev:
        shift_dev, shift_labels = raw_images(args.cifar102_dev)
        datasets += ((pixels(shift_dev, size), shift_labels),)
        extra_source = (primary, labels[training])
        if args.cifar102_train:
            shift_train, train_labels = raw_images(args.cifar102_train)
            extra_source = (pixels(shift_train, size), train_labels)
    validation = datasets
    if not args.single_size:
        release = read_bundle(RELEASE)
        validation = prepare_validation(datasets, release)
        with (MIXED / "fusion_scale.csv").open(newline="", encoding="utf-8") as file:
            previous_numerator = int(next(csv.DictReader(file))["numerator"])
        controls = (compare(validation, "formal", replay_scores(validation, release), DENOMINATOR),
                    compare(validation, "previous_mixed", replay_scores(validation, read_bundle(MIXED)), previous_numerator))
        table(args.out / "controls.csv", controls)
        print(controls, flush=True)
    anchor = QuadrantNet(RELEASE / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    original = predict(anchor, teacher_images.contiguous(memory_format=torch.channels_last))
    flipped = predict(anchor, teacher_images.flip(-1).contiguous(memory_format=torch.channels_last))
    anchor_scores = F.softmax(torch.stack((original, flipped), dim=1) / 2, dim=-1)
    train(args, primary, torch.from_numpy(labels[training]), stl[stl_train], stl_labels[stl_train],
          coco, anchor_scores, cifar[training[:2048]], validation, scale, extra_source)


if __name__ == "__main__":
    main()
