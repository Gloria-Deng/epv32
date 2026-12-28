"""Measure subject and context detail, then compare same-cost 12×12 models."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from cifar_pixels import area_pixels
from diagnose_cifar_transfer import raw_images, table
from eval_cifar_flip import CLASSES
from prepare_cifar_robust_sources import FOCUS, target_boxes
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores
from train_cifar_transfer import pixels

FOUR = (1, 3, 5, 9)


def view_as_input(images):
    return pixels(images.transpose(0, 3, 1, 2), 12)


def coarse(images):
    source = torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).float()
    low = F.avg_pool2d(source, 4)
    return F.interpolate(low, size=(32, 32), mode="bilinear", align_corners=False).numpy().transpose(0, 2, 3, 1)


def groups(labels):
    return (("all", np.ones(len(labels), dtype=bool)), *((CLASSES[i], labels == i) for i in FOUR))


def comparison(source, labels, before, after):
    rows = []
    for name, mask in groups(labels):
        if not mask.any():
            continue
        old = before[mask] == labels[mask]
        new = after[mask] == labels[mask]
        rows.append(dict(source=source, category=name, photos=len(old), original=int(old.sum()), changed=int(new.sum()),
                         corrected=int((~old & new).sum()), regressed=int((old & ~new).sum()),
                         predicted_as=(CLASSES[np.bincount(after[mask][~new], minlength=10).argmax()]
                                       if not new.all() else "")))
    return rows


def detail_pair(args):
    with args.manifest.open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    with np.load(args.data) as data:
        images, labels = data["images"], data["labels"]
    by_photo = target_boxes(args.classes, args.boxes)
    masks = []
    for record, label in zip(records, labels, strict=True):
        width, height = int(record["width"]), int(record["height"])
        side = min(width, height)
        left, top = (width - side) / 2, (height - side) / 2
        x = (left + (np.arange(32) + .5) * side / 32) / width
        y = (top + (np.arange(32) + .5) * side / 32) / height

        def visible(box):
            x0, y0, x1, y1 = box
            return max(0., min(x1 * width, left + side) - max(x0 * width, left)) * max(
                0., min(y1 * height, top + side) - max(y0 * height, top))

        box = max((box for name, box in by_photo[record["open_images_id"]] if FOCUS[name] == label), key=visible)
        x0, y0, x1, y1 = box
        masks.append(((x >= x0) & (x < x1))[None, :] & ((y >= y0) & (y < y1))[:, None])
    subject = np.stack(masks)[..., None]
    reduced = coarse(images)
    area10 = torch.from_numpy(area_pixels(images.transpose(0, 3, 1, 2), 10)).float()
    restored = F.interpolate(area10, size=(32, 32), mode="bilinear", align_corners=False).numpy()
    variants = (("photo", images),
                ("subject_reduced", np.where(subject, reduced, images)),
                ("context_reduced", np.where(subject, images, reduced)),
                ("whole_photo_10", restored.transpose(0, 2, 3, 1)))
    model = read_bundle(args.model)
    views = [view.round().astype(np.uint8) for _, view in variants]
    if args.views:
        np.savez_compressed(args.views, images=np.concatenate(views), labels=np.tile(labels, len(views)))
    logits = [int8_scores(view_as_input(view), *model) for view in views]
    predictions = [scores.argmax(1) for scores in logits]
    table(args.out / "detail_by_class.csv",
          [row for (name, _), prediction in zip(variants[1:], predictions[1:], strict=True)
           for row in comparison(name, labels, predictions[0], prediction)])
    table(args.out / "detail_by_image.csv",
          [dict(photo=row["open_images_id"], label=int(label), box_fraction=float(amount),
                 original=int(a), subject_reduced=int(b), context_reduced=int(c), whole_photo_10=int(e))
           for row, label, amount, a, b, c, e in zip(records, labels, subject.mean((1, 2, 3)), *predictions,
                                                      strict=True)])


def load_sources(paths):
    return {path.stem: (pixels(images, 12), labels)
            for path in paths for images, labels in (raw_images(path),)}


def validation(model, data):
    return {name: int8_scores(inputs, *model).argmax(1) for name, (inputs, _) in data.items()}


def scores_by_source(before, after, data):
    return [row for name, (_, labels) in data.items()
            for row in comparison(name, labels, before[name], after[name])]


def train_one(start, treatment, target, general, dev, work):
    seed = 29571
    rng = torch.Generator().manual_seed(seed)
    original, altered, labels = target
    reference = read_bundle(start)
    raw_predictions = validation(reference, dev)
    net = QuadrantNet(start / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    net.backbone.c1.requires_grad_(False)
    net.backbone.b1.requires_grad_(False)
    optimizer = torch.optim.AdamW(({"params": net.head.parameters(), "lr": .0008},
                                  {"params": net.backbone.c2.parameters(), "lr": .00045},
                                  {"params": net.backbone.b2.parameters(), "lr": .0002}), weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4, eta_min=.00007)
    bank = torch.cat([x for x, _ in general.values()])
    expected = torch.from_numpy(np.concatenate([y for _, y in general.values()])).long()
    bank_ranges = np.cumsum([0, *(len(y) for _, y in general.values())])
    teach = torch.from_numpy(np.stack([int8_scores(bank, *reference),
                                       int8_scores(bank.flip(-1), *reference)], axis=1)).float()
    focus = [torch.where(labels == index)[0] for index in FOUR]
    calibration = torch.cat([original[::3], bank[::8]])
    rows = []
    best = None
    for epoch in range(1, 5):
        net.train()
        net.backbone.b1.eval()
        for _ in range(72):
            ids = torch.cat([group[torch.randint(len(group), (16,), generator=rng)] for group in focus])
            general_ids = torch.cat([torch.randint(low, high, (64,), generator=rng)
                                     for low, high in zip(bank_ranges[:-1], bank_ranges[1:], strict=True)])
            a, b, background = original[ids].clone(), altered[ids].clone(), bank[general_ids].clone()
            mirror = torch.rand(len(ids), generator=rng) < .5
            a[mirror], b[mirror] = a[mirror].flip(-1), b[mirror].flip(-1)
            flip = torch.rand(len(background), generator=rng) < .5
            background[flip] = background[flip].flip(-1)
            if not treatment:
                b = a
            x = torch.cat((a, b, background)).contiguous(memory_format=torch.channels_last)
            first, second, general_output = net(x).split((len(a), len(a), len(background)))
            photo_loss = (F.cross_entropy(first, labels[ids]) + F.cross_entropy(second, labels[ids])) * .5
            general_loss = F.cross_entropy(general_output, expected[general_ids])
            consistency = F.kl_div(F.log_softmax(second / 2, dim=1), F.softmax(first.detach() / 2, dim=1),
                                   reduction="batchmean")
            anchor = F.softmax(teach[general_ids, flip.long()] / 12, dim=1)
            preserve = F.kl_div(F.log_softmax(general_output / 2, dim=1), anchor, reduction="batchmean")
            loss = .25 * photo_loss + .75 * general_loss + .12 * consistency + .65 * preserve
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        candidate = quantize(net, calibration)
        measure = scores_by_source(raw_predictions, validation(candidate, dev), dev)
        totals = [(row["changed"] - row["original"]) / row["photos"] for row in measure if row["category"] == "all"]
        rank = float(np.mean(totals) + .5 * min(totals))
        rows.extend(dict(start=start.name, treatment=treatment, epoch=epoch, selection=rank, **row) for row in measure)
        print(start.name, treatment, epoch, round(rank, 5), totals, flush=True)
        if best is None or rank > best:
            best = rank
            work.mkdir(exist_ok=True)
            export_candidate(work, net, *candidate, (bank[:24].numpy(), expected[:24].numpy()))
            table(work / "selection.csv", [dict(start=start.name, treatment=treatment, epoch=epoch, selection=rank)])
    return rows


def fit(args):
    with np.load(args.data) as data:
        images, labels, subject = data["images"], data["labels"], data["masks"]
    other = .2 * images + .8 * coarse(images)
    altered = np.where(subject[..., None], images, other).round().astype(np.uint8)
    target = view_as_input(images), view_as_input(altered), torch.from_numpy(labels).long()
    training, dev = load_sources(args.train), load_sources(args.dev)
    measures = []
    for start in args.start:
        for treatment in (False, True):
            directory = args.out / (start.name + ("_coarse_context" if treatment else "_ordinary"))
            measures.extend(train_one(start, treatment, target, training, dev, directory))
    table(args.out / "development.csv", measures)


def assess(args):
    dev = load_sources(args.eval)
    rows = []
    predictions = []
    for reference, control, candidate in args.pair:
        original = validation(read_bundle(reference), dev)
        ordinary = validation(read_bundle(control), dev)
        changed = validation(read_bundle(candidate), dev)
        for kind, before, after in (("coarse_vs_start", original, changed), ("ordinary_vs_start", original, ordinary),
                                    ("coarse_vs_ordinary", ordinary, changed)):
            rows.extend(dict(start=reference.name, comparison=kind, **row)
                        for row in scores_by_source(before, after, dev))
        for source, (_, label) in dev.items():
            predictions.extend(dict(start=reference.name, source=source, index=i, label=int(y),
                                    initial=int(a), ordinary=int(b), coarse_context=int(c))
                               for i, (y, a, b, c) in enumerate(zip(label, original[source], ordinary[source],
                                                                    changed[source], strict=True)))
    table(args.out / "accuracy.csv", rows)
    table(args.out / "predictions.csv", predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    detail = command.add_parser("detail")
    for name in ("data", "manifest", "classes", "boxes", "model"):
        detail.add_argument("--" + name, type=Path, required=True)
    detail.add_argument("--views", type=Path, help="write all four views in board input order")
    training = command.add_parser("fit")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--start", action="append", type=Path, required=True)
    for name in ("train", "dev"):
        training.add_argument("--" + name, nargs="+", type=Path, required=True)
    evaluation = command.add_parser("assess")
    evaluation.add_argument("--eval", nargs="+", type=Path, required=True)
    evaluation.add_argument("--pair", nargs=3, action="append", type=Path, required=True)
    for mode in (detail, training, evaluation):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    {"detail": detail_pair, "fit": fit, "assess": assess}[args.mode](args)


if __name__ == "__main__":
    main()
