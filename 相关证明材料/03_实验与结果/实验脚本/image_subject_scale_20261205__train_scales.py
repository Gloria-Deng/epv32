"""Train matched INT8 classifiers with paired full and small foreground scenes."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from diagnose_cifar_transfer import raw_images, table
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores, predict, split_indices
from train_cifar_transfer import pixels, stl_split

FOCUS = {"car": 1, "cat": 3, "dog": 5, "truck": 9}
DOMAINS = ("cifar", "cifar102", "stl", "context", "coco")
SIZE = 12
RATIOS = (.55, .17, .10, .09, .09)


def scene(foreground, mask, canvas, length, location):
    ys, xs = np.where(mask)
    cut = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    alpha = mask[cut].astype(np.float32)
    color = foreground[cut].astype(np.float32) * alpha[:, :, None]
    rows, cols = alpha.shape
    scale = length / max(rows, cols)
    cols, rows = max(1, round(cols * scale)), max(1, round(rows * scale))
    alpha = cv2.resize(alpha, (cols, rows), interpolation=cv2.INTER_LINEAR)
    color = cv2.resize(color, (cols, rows), interpolation=cv2.INTER_LINEAR)
    top, left = round(location[0] * (32-rows)), round(location[1] * (32-cols))
    output = canvas.copy()
    base = output[top:top+rows, left:left+cols]
    base[:] = np.rint(color + base * (1-alpha[:, :, None])).clip(0, 255).astype(np.uint8)
    return output


def paired_scales(path, mode, seed):
    with np.load(path) as arrays:
        rgb, masks, backgrounds, labels = (arrays[key] for key in ("images", "masks", "clean_backgrounds", "labels"))
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(np.isin(labels, list(FOCUS.values())))
    scenes, classes = [], []
    for _ in range(3):
        donors = rng.integers(0, len(rgb), size=len(ids))
        sizes = rng.integers(11, 20, size=len(ids))
        shifts = rng.uniform(.03, .97, (len(ids), 2))
        for i, donor, length, location in zip(ids, donors, sizes, shifts, strict=True):
            if mode == "center":
                length, location = 24, (.5, .5)
            scenes.append(scene(rgb[i], masks[i], backgrounds[donor], length, location))
            classes.append(labels[i])
    return pixels(np.stack(scenes).transpose(0, 3, 1, 2), SIZE), torch.tensor(classes, dtype=torch.long)


def data(path, size=SIZE):
    raw, labels = raw_images(path)
    return pixels(raw, size), torch.from_numpy(labels).long()


def grouped(labels):
    return [torch.where(labels == category)[0] for category in labels.unique().tolist()]


def choose(groups, each, rng):
    return torch.cat([group[torch.randint(len(group), (each,), generator=rng)] for group in groups])


def prepare(args):
    orig, orig_labels = data(args.cifar)
    validation, training = split_indices(len(orig))
    stl, stl_labels = data(args.stl)
    stl_training, stl_validation = stl_split(stl_labels.numpy())
    shift = data(args.shift_train)
    context = data(args.context_train)
    sources = {
        "cifar": (orig[training], orig_labels[training]), "cifar102": shift,
        "stl": (stl[stl_training], stl_labels[stl_training]), "context": context,
    }
    if args.mode != "retain":
        sources["coco"] = paired_scales(args.coco_train, args.mode, args.seed + 40)
    held = {
        "cifar": (orig[validation], orig_labels[validation]), "cifar102": data(args.shift_dev),
        "stl": (stl[stl_validation], stl_labels[stl_validation]),
        "context": data(args.context_dev), "coco": data(args.coco_dev),
    }
    sampler = torch.Generator().manual_seed(20261257)
    calibration = torch.cat([
        sources[name][0][choose(grouped(sources[name][1]), each, sampler)]
        for name, each in zip(("cifar","cifar102","stl","context"), (128,32,16,20), strict=True)
    ])
    anchors = (data(args.cifar, 10)[0][training], shift[0])
    if args.mode == "retain":
        anchors += (context[0],)
    return sources, held, calibration, anchors


def evaluate(name, params, validation):
    record = dict(checkpoint=name)
    for source, (images, labels) in validation.items():
        outcome = int8_scores(images, *params).argmax(axis=1)
        true_labels = labels.numpy()
        correct = outcome == true_labels
        record[source] = int(correct.sum())
        record[source+"_n"] = len(true_labels)
        for label, index in FOCUS.items():
            subset = true_labels == index
            record[source+"_"+label] = int((correct & subset).sum())
            record[source+"_"+label+"_n"] = int(subset.sum())
    return record


@torch.inference_mode()
def teachers(anchors, bundles):
    scores = []
    for images, bundle in zip(anchors, bundles, strict=True):
        model = QuadrantNet(bundle / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
        original = predict(model, images.contiguous(memory_format=torch.channels_last))
        flipped = predict(model, images.flip(-1).contiguous(memory_format=torch.channels_last))
        scores.append(F.softmax(torch.stack((original, flipped), dim=1) / 2., dim=-1))
    return scores


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    samples = torch.Generator().manual_seed(args.seed + 2)
    source, held, calibration, anchors = prepare(args)
    retain = args.mode == "retain"
    names = tuple(source)
    tutors = (args.cifar_teacher, args.shift_teacher, args.initial) if retain else (args.cifar_teacher, args.shift_teacher)
    supervision = ((0, 1.4), (1, 1.0), (3, 1.5)) if retain else ((0, 1.4), (1, .65))
    weights = (.48, .27, .10, .15) if retain else RATIOS
    sample_counts = (4, 3, 8) if retain else (3, 3, 6, 6)
    anchor = teachers(anchors, tutors)
    model = QuadrantNet(args.initial / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": .00024 if retain else .00045},
        {"params": model.head.parameters(), "lr": .00070 if retain else .0011},
    ], weight_decay=1.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00008)
    extra = [grouped(source[name][1]) for name in names[1:]]
    output = [evaluate("initial", read_bundle(args.initial), held)]
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids in torch.randperm(len(source["cifar"][1]), generator=rng).split(256):
            slices = [ids, *(choose(groups, n, samples) for groups, n in zip(extra, sample_counts, strict=True))]
            inputs = [source[name][0][ids] for name, ids in zip(names, slices, strict=True)]
            labels = [source[name][1][ids] for name, ids in zip(names, slices, strict=True)]
            batch = torch.cat(inputs)
            flipped = torch.rand(len(batch), generator=rng) < .5
            batch[flipped] = batch[flipped].flip(-1)
            sizes = [len(item) for item in slices]
            logits = model(batch.contiguous(memory_format=torch.channels_last)).split(sizes)
            mirror = flipped.split(sizes)
            loss = sum(weight * F.cross_entropy(predicted, actual)
                       for weight, predicted, actual in zip(weights, logits, labels, strict=True))
            for scores, (i, weight) in zip(anchor, supervision, strict=True):
                expected = scores[slices[i], mirror[i].long()]
                loss += weight * F.kl_div(F.log_softmax(logits[i] / 2., dim=-1), expected, reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        print("Epoch", epoch, flush=True)
        if retain or epoch in (args.epochs//2, args.epochs):
            distilled = args.out / f"epoch{epoch}"
            distilled.mkdir(exist_ok=True)
            integer = quantize(model, calibration)
            train_x, train_y = source["cifar"]
            export_candidate(distilled, model, *integer, (train_x[:24].numpy(), train_y[:24].numpy()))
            output.append(evaluate(distilled.name, integer, held))
            print({name: output[-1][name] for name in DOMAINS}, flush=True)
    table(args.out / "development.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar","stl","coco-train","coco-dev","context-train","context-dev","shift-train","shift-dev",
                 "cifar-teacher","shift-teacher","initial","out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("center","scale","retain"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
