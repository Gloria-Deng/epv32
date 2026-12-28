"""Fit paired 12×12 INT8 models with and without cross-context feature mixing."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from collect_nico_contexts import LABELS
from diagnose_cifar_transfer import raw_images, table
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores, predict, split_indices
from train_cifar_transfer import pixels, stl_split

REGIONS = ("dim", "grass")
WIDTH = 12
PER_CONTEXT = 4
REGULAR_WEIGHT = .20


class ContextNet(QuadrantNet):
    def __init__(self, weights):
        super().__init__(weights, include_mean=True)
        self.context_mix = None

    def first_conv(self, x):
        features = super().first_conv(x)
        if self.context_mix is None:
            return features
        count, weights, peers = self.context_mix
        mixed = features[-count:]
        variance, mean = torch.var_mean(mixed, dim=(2, 3), correction=0, keepdim=True)
        deviation = torch.sqrt(variance + 1e-5).detach()
        mean = mean.detach()
        new_mean = torch.lerp(mean, mean[peers], weights)
        new_deviation = torch.lerp(deviation, deviation[peers], weights)
        mixed = (mixed - mean) * (new_deviation / deviation) + new_mean
        return torch.cat((features[:-count], mixed), dim=0).contiguous(memory_format=torch.channels_last)


def source(path):
    raw, labels = raw_images(path)
    return pixels(raw, WIDTH), labels


def evaluate(who, model, parts):
    result = dict(candidate=who)
    for name, (images, labels) in parts.items():
        learned = int8_scores(images, *model).argmax(axis=1)
        correct = learned == labels
        result[name] = int(correct.sum())
        result[name+"_n"] = len(labels)
        for category, index in LABELS.items():
            mask = labels == index
            result[name+"_"+category] = int((correct & mask).sum())
            result[name+"_"+category+"_n"] = int(mask.sum())
    return result


def context_pool(path):
    photos, labels = source(path)
    with np.load(path) as data:
        contexts = data["context"]
    pools = [torch.from_numpy(np.flatnonzero((labels == index) & (contexts == domain)))
             for index in LABELS.values() for domain in REGIONS]
    return photos, torch.from_numpy(labels), pools


def select_context(pools, generator):
    return torch.cat([pool[torch.randint(len(pool), size=(PER_CONTEXT,), generator=generator)]
                      for pool in pools])


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    sampling = torch.Generator().manual_seed(args.seed + 1)
    contextual = torch.Generator().manual_seed(args.seed + 2)
    style = np.random.default_rng(args.seed + 3)
    cifar, cifar_labels = source(args.cifar)
    dev_ids, train_ids = split_indices(len(cifar))
    train_labels = torch.from_numpy(cifar_labels[train_ids]).long()
    stl, stl_labels = source(args.stl)
    _, stl_dev_ids = stl_split(stl_labels)
    extra, extra_labels, pools = context_pool(args.context_train)
    validation = {
        "cifar": (cifar[dev_ids], cifar_labels[dev_ids]),
        "stl": (stl[stl_dev_ids], stl_labels[stl_dev_ids]),
        "cifar102": source(args.cifar102_dev),
        "context": source(args.context_dev),
    }
    calibration_ids = select_context(pools, torch.Generator().manual_seed(20261205))
    calibration = torch.cat((cifar[train_ids[:1536]], extra[calibration_ids]))
    initial = QuadrantNet(args.initial / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    clean = cifar[train_ids].contiguous(memory_format=torch.channels_last)
    scores = torch.stack((predict(initial, clean), predict(initial, clean.flip(-1))), dim=1)
    anchor = F.softmax(scores / 2., dim=-1)
    model = ContextNet(args.initial / "model.pt").to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 0.00045},
        {"params": model.head.parameters(), "lr": 0.0012},
    ], weight_decay=1.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00008)
    donor = torch.arange(len(pools) * PER_CONTEXT).reshape(len(LABELS), len(REGIONS), PER_CONTEXT)
    settings = [evaluate("initial", read_bundle(args.initial), validation)]
    print("Initial", settings[0], flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(clean), generator=sampling).split(256):
            retained = clean[indices]
            sampled = select_context(pools, contextual)
            batch = torch.cat((retained, extra[sampled]))
            flipped = torch.rand(len(batch), generator=sampling) < .5
            batch[flipped] = batch[flipped].flip(-1)
            if args.mode == "style" and style.random() < .5:
                shift = int(style.integers(1, len(REGIONS)))
                peers = donor.roll(shifts=shift, dims=1).flatten()
                values = torch.from_numpy(style.beta(.5, .5, len(sampled)).astype(np.float32))
                model.context_mix = len(sampled), values[:, None, None, None], peers
            logits = model(batch.contiguous(memory_format=torch.channels_last))
            model.context_mix = None
            main = logits[:len(indices)]
            contexts = logits[len(indices):]
            base_loss = F.cross_entropy(main, train_labels[indices])
            context_loss = F.cross_entropy(contexts, extra_labels[sampled])
            distill = F.kl_div(F.log_softmax(main / 2., dim=-1), anchor[indices, flipped[:len(indices)].long()],
                               reduction="batchmean")
            loss = (1.-REGULAR_WEIGHT)*base_loss + REGULAR_WEIGHT*context_loss + 1.8*distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        print("Epoch", epoch, flush=True)
        if epoch in (args.epochs//2, args.epochs):
            result = args.out / f"epoch{epoch}"
            result.mkdir(exist_ok=True)
            integer = quantize(model, calibration)
            export_candidate(result, model, *integer, (clean[:24].numpy(), train_labels[:24].numpy()))
            settings.append(evaluate(result.name, integer, validation))
            print(settings[-1], flush=True)
    table(args.out / "development.csv", settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "cifar", "stl", "cifar102-dev", "context-train", "context-dev", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("ordinary", "style"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
