"""Train compact vehicle framing models and select weights on held development photos."""

import argparse
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vehicle_locator import ANCHORS, STRIDES, VehicleLocator, coverage, peak, square


class Locator(nn.Module):
    def __init__(self, output=4):
        super().__init__()
        inputs = (3, 8, 12)
        outputs = (8, 12, 16)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(i, o, 3, s, padding=1, bias=False),
                                                  nn.BatchNorm2d(o), nn.ReLU())
                                    for i, o, s in zip(inputs, outputs, STRIDES, strict=True))
        self.head = nn.Conv2d(outputs[-1], output, 1)
        with torch.no_grad():
            self.head.bias[-1] = -1.2

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def inputs(path):
    with np.load(path) as data:
        frames = torch.from_numpy(data["previews"]).permute(0, 3, 1, 2).float()/127.5-1.
        box = torch.from_numpy(data["boxes"])
        labels = data["labels"]
    return frames.contiguous(memory_format=torch.channels_last), box, labels


def augmented(images, boxes, generator):
    count = len(images)
    mirrors = torch.rand(count, generator=generator) < .5
    boxes[:, 0] = torch.where(mirrors, 1.-boxes[:, 0]-boxes[:, 2], boxes[:, 0])
    images[mirrors] = images[mirrors].flip(-1)
    gains = .8+.4*torch.rand((count, 3, 1, 1), generator=generator)
    brightness = .22*torch.rand((count, 1, 1, 1), generator=generator)-.11
    images = (images*gains+brightness).clamp(-1., 1.)
    return images.contiguous(memory_format=torch.channels_last), boxes


def cost(scores, boxes):
    size = scores.shape[-1]
    center = ((boxes[:, :2]+boxes[:, 2:]/2)*size).clamp(0, size-.001)
    cell = center.long()
    offset = center-cell-.5
    classify = F.cross_entropy(scores[:, 0].flatten(1), cell[:, 1]*size+cell[:, 0])
    at_center = scores[torch.arange(len(scores)), 1:, cell[:, 1], cell[:, 0]]
    center_loss = F.smooth_l1_loss(at_center[:, :2], offset, beta=.25)
    side = boxes[:, 2:].max(1).values.clamp(.06, 1.).log()
    size_loss = F.smooth_l1_loss(at_center[:, 2], side, beta=.3)
    return classify+2*center_loss+1.5*size_loss


def anchor_cost(scores, boxes):
    count = scores.shape[-1]
    centers = (torch.arange(count, dtype=scores.dtype)+.5)/count
    extent = torch.as_tensor(ANCHORS, dtype=scores.dtype).reshape(-1, 1)
    starts = (centers-extent/2).clamp_min(0).minimum(1-extent)
    x, y = starts[:, None, :], starts[:, :, None]
    side = extent[:, :, None]
    x0, y0, width, height = (axis[:, None, None, None] for axis in boxes.T)
    cover_x = ((x+side).minimum(x0+width)-x.maximum(x0)).clamp_min(0)/width
    cover_y = ((y+side).minimum(y0+height)-y.maximum(y0)).clamp_min(0)/height
    covered = cover_x*cover_y
    target = ((covered-.45)/.45).clamp(0, 1)
    losses = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
    weights = 1+3*target
    return (losses*weights).mean()


@torch.no_grad()
def inference(model, frames):
    model.eval()
    return torch.cat([model(batch).permute(0, 2, 3, 1) for batch in frames.split(96)]).numpy()


def measure(scores, boxes, labels, scale):
    estimated = [square(peak(score), scale) for score in scores]
    retained = np.array([coverage(box, view) for box, view in zip(boxes, estimated, strict=True)])
    kept = [int((retained[labels == label] >= .8).sum()) for label in (1, 9)]
    return kept, float(retained.mean())


def fit(seed, train, development, epochs, anchors):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+10)
    model = Locator(len(ANCHORS) if anchors else 4).to(memory_format=torch.channels_last)
    loss_function = anchor_cost if anchors else cost
    scale = 1. if anchors else 1.65
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    frames, boxes, _ = train
    dev_frames, dev_boxes, dev_labels = development
    candidates = []
    winner, best = None, (-1., -1.)
    for epoch in range(1, epochs+1):
        model.train()
        for indices in torch.randperm(len(frames), generator=generator).split(48):
            images, targets = augmented(frames[indices], boxes[indices], generator)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(images), targets)
            loss.backward()
            optimizer.step()
        schedule.step()
        counts, retained = measure(inference(model, dev_frames), dev_boxes.numpy(), dev_labels, scale)
        rank = (min(counts)+.35*sum(counts), retained)
        row = dict(seed=seed, epoch=epoch, cars_kept=counts[0], trucks_kept=counts[1],
                   mean_visible_fraction=round(retained, 5), selection=rank[0])
        if rank > best:
            best, winner = rank, deepcopy(model)
        candidates.append(row)
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            print(seed, epoch, *counts, round(retained, 3), flush=True)
    return best, winner, candidates


@torch.no_grad()
def export(model, path):
    weights = {}
    for index, (conv, bn, _) in enumerate(model.blocks):
        gain = bn.weight/(bn.running_var+bn.eps).sqrt()
        kernel = conv.weight*gain[:, None, None, None]
        weights[f"weight_{index}"] = kernel.permute(1, 2, 3, 0).numpy().copy()
        weights[f"bias_{index}"] = (bn.bias-bn.running_mean*gain).numpy().copy()
    weights["weight_3"] = model.head.weight.permute(1, 2, 3, 0).numpy().copy()
    weights["bias_3"] = model.head.bias.numpy().copy()
    np.savez_compressed(path, **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--anchors", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    train = inputs(args.sets/"training.npz")
    dev = inputs(args.sets/"development.npz")
    trials = [fit(seed, train, dev, args.epochs, args.anchors) for seed in (20261421, 20261422)]
    rows = [row for _, _, history in trials for row in history]
    best, model, _ = max(trials, key=lambda trial: trial[0])
    path = args.out/"weights.npz"
    export(model, path)
    with (args.out/"training.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stored = VehicleLocator(path)
    with np.load(args.sets/"development.npz") as data:
        photos = data["previews"][:24]
    torch_results = inference(model, dev[0][:len(photos)])
    np.testing.assert_allclose([stored.position(image) for image in photos],
                               [peak(image) for image in torch_results], atol=2e-6, rtol=2e-5)
    print("Selected", best, "model bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
