"""Train a 32×32 CIFAR-10 teacher and export both orientations of the training images."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_cifar_quadrants import predict, split_indices
from train_cifar_retrained import dataset


def teacher_model():
    layers = []
    for source, target in ((3, 32), (32, 64), (64, 96)):
        layers.extend((nn.Conv2d(source, target, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(target), nn.ReLU(),
                       nn.Conv2d(target, target, 3, padding=1, bias=False),
                       nn.BatchNorm2d(target), nn.ReLU()))
    layers.extend((nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(384, 10)))
    return nn.Sequential(*layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="CIFAR-10 training parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261203)
    images, labels = dataset(args.train, size=32)
    x = images.contiguous(memory_format=torch.channels_last)
    validation, train = split_indices(len(labels))
    vx = x[validation]
    model = teacher_model().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0001)
    checkpoint = args.out / "teacher.pt"
    best = 0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in train[torch.randperm(len(train))].split(256):
            batch = x[indices].contiguous(memory_format=torch.channels_last)
            mirror = torch.rand(len(indices)) < 0.5
            batch[mirror] = batch[mirror].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(batch), labels[indices]).backward()
            optimizer.step()
        schedule.step()
        correct = int((predict(model, vx).argmax(1) == labels[validation]).sum())
        if correct > best:
            best, best_epoch = correct, epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"Teacher epoch {epoch}: {correct}/{len(validation)}", flush=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    original = predict(model, x)
    mirrored = torch.cat([predict(model, batch.flip(-1)) for batch in x.split(512)])
    torch.save(torch.stack((original, mirrored)), args.out / "teacher_scores.pt")
    print(f"Teacher selected epoch {best_epoch}: {best}/{len(validation)}", flush=True)


if __name__ == "__main__":
    main()
