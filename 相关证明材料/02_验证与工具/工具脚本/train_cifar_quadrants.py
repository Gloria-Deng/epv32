"""Train and compare four-quadrant CIFAR-10 models at 8×8, 10×10, or 12×12."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from copy import deepcopy
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autotile.parser import load_model
from train_cifar_int8 import build_model, export_header, forward_int8, make_int8_model
from train_cifar_retrained import dataset


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.cifar_quadrants import int8_parameters, load_head, quantize_head, scores_from_features


class QuadrantNet(nn.Module):
    def __init__(self, checkpoint, include_mean=False, include_centre=False):
        super().__init__()
        self.backbone = build_model()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.warm_start = "head.weight" in weights
        backbone = {name.removeprefix("backbone."): value for name, value in weights.items()
                    if name.startswith("backbone.")} if self.warm_start else weights
        self.backbone.load_state_dict(backbone)

        self.backbone.fc.requires_grad_(False)
        self.include_mean = include_mean or include_centre
        self.include_centre = include_centre
        self.head = nn.Linear(64 + 64 * self.include_mean + 16 * include_centre, 10)
        if self.warm_start:
            with torch.no_grad():
                self.head.weight.zero_()
                shared = min(self.head.in_features, weights["head.weight"].shape[1])
                self.head.weight[:, :shared].copy_(weights["head.weight"][:, :shared])
                self.head.bias.copy_(weights["head.bias"])

    def first_conv(self, x):
        backbone = self.backbone
        return F.relu(backbone.b1(backbone.c1(x)))

    def forward(self, x):
        backbone = self.backbone
        x = self.first_conv(x)
        x = F.relu(backbone.b2(backbone.c2(x)))
        region = x.shape[-1] // 2
        features = F.max_pool2d(x, region).permute(0, 2, 3, 1).reshape(x.size(0), 64)
        if self.include_mean:
            means = F.avg_pool2d(x, region).permute(0, 2, 3, 1).reshape(x.size(0), 64)
            features = torch.cat((features, means), dim=1)
        if self.include_centre:
            centre = x[:, :, region - 1:region + 1, region - 1:region + 1].mean(dim=(2, 3))
            features = torch.cat((features, centre), dim=1)
        return self.head(features)


def split_indices(size):
    shuffle = torch.randperm(size, generator=torch.Generator().manual_seed(20261202))
    return shuffle[:4000], shuffle[4000:]


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def int8_scores(pixels, params, head):
    scores = []
    for batch in pixels.split(256):
        _, layers = forward_int8(batch.numpy(), params, want_layers=True)
        scores.append(scores_from_features(layers["l2"], head))
    return np.concatenate(scores)


@torch.inference_mode()
def predict(net, inputs):
    net.eval()
    return torch.cat([net(batch) for batch in inputs.split(512)])


def export_candidate(directory, net, params, head, builtin):
    samples, labels = builtin
    scores, layers = forward_int8(samples, params, want_layers=True)
    export_header(params, samples, labels, scores, layers,
                  output=directory / "cifar_int8.h")
    weights, bias, multiplier, shift = head
    np.savez(directory / "cifar_quadrants.npz", weights=weights, bias=bias,
             multiplier=multiplier, shift=shift)
    torch.save(net.state_dict(), directory / "model.pt")


def translated_inputs(raw, indices, generator):

    shifts = torch.randint(-2, 3, (len(indices), 2), generator=generator)
    coordinates = (torch.arange(32) - shifts[:, :, None]).clamp_(0, 31)
    rgb = raw[indices].permute(0, 2, 3, 1)
    rgb = rgb[torch.arange(len(indices))[:, None, None], coordinates[:, 0, :, None],
              coordinates[:, 1, None, :]].permute(0, 3, 1, 2)
    return F.avg_pool2d(rgb.float(), 4) / 127.5 - 1


def train_candidate(mode, seed, epochs, initial, pixels, x, y, train, val, directory, builtin, teacher,
                    *, raw=None, include_mean=False, include_centre=False):
    torch.manual_seed(seed)
    directory.mkdir(parents=True, exist_ok=True)
    net = QuadrantNet(initial, include_mean, include_centre)
    frozen = mode == "frozen"
    if frozen:
        net.backbone.requires_grad_(False)
    groups = [{"params": net.head.parameters(), "lr": 0.003 if net.warm_start else 0.008}]
    if not frozen:
        groups.append({"params": (p for p in net.backbone.parameters() if p.requires_grad),
                       "lr": 0.0008 if net.warm_start else 0.002})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(seed)
    translation = torch.Generator().manual_seed(seed)
    calibration = pixels[train[:2048]].numpy()
    valid_pixels, valid_x, labels = pixels[val], x[val], y[val].numpy()
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        if frozen:
            net.backbone.eval()
        for indices in train[torch.randperm(len(train), generator=shuffle)].split(256):
            inputs = x[indices] if raw is None else translated_inputs(raw, indices, translation)
            mirror = torch.rand(len(indices), generator=shuffle) < 0.5
            inputs[mirror] = inputs[mirror].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            logits = net(inputs)
            loss = F.cross_entropy(logits, y[indices])
            if mode == "distilled":
                temperature = 3.0
                logits_teacher = teacher[mirror.long(), indices]
                soft_loss = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                                     F.softmax(logits_teacher / temperature, dim=1), reduction="batchmean")
                loss = 0.6 * loss + 0.4 * temperature**2 * soft_loss
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 4 and epoch not in (1, epochs):
            continue
        floating = predict(net, valid_x).argmax(dim=1).numpy()
        params = make_int8_model(deepcopy(net.backbone).double(), calibration, input_scale=1 / 127)
        _, activations = forward_int8(calibration, params, want_layers=True)
        head = quantize_head(net.head.weight.detach().numpy(), net.head.bias.detach().numpy(),
                             activations["l2"], params["S"]["l2"])
        scores = int8_scores(valid_pixels, params, head)
        integer = scores.argmax(axis=1)
        correct = int((integer == labels).sum())
        print(f"{directory.name} epoch {epoch}: float {(floating == labels).sum()}, INT8 {correct}", flush=True)
        if best is None or correct > best[0]:
            best = correct, epoch, floating, integer, scores
            export_candidate(directory, net, params, head, builtin)
    correct, epoch, floating, integer, scores = best
    write_csv(directory / "validation.csv", ["index", "label", "float_prediction", "int8_prediction",
              *(f"score{i}" for i in range(10))], zip(val.tolist(), labels, floating, integer, *scores.T))
    return correct, epoch, floating, integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="CIFAR-10 training parquet")
    parser.add_argument("--initial", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--size", type=int, choices=(8, 10, 12), default=8)
    parser.add_argument("--teacher", type=Path, help="teacher scores for both orientations")
    parser.add_argument("--translate", action="store_true", help="translate the original RGB training images by up to two pixels")
    parser.add_argument("--include-mean", action="store_true", help="append each region's mean to its maximum")
    parser.add_argument("--include-centre", action="store_true", help="append a mean over the four central pixels")
    parser.add_argument("--modes", nargs="+", choices=("frozen", "joint", "distilled"),
                        default=("frozen", "joint"))
    args = parser.parse_args()
    if "distilled" in args.modes and not args.teacher:
        parser.error("--teacher is required with distilled training")
    if args.translate and "distilled" in args.modes:
        parser.error("the stored teacher predictions only cover the original and flipped images")
    if args.translate and args.size != 8:
        parser.error("--translate currently uses 8 × 8 area pooling")
    torch.set_num_threads(args.threads)
    pixels, y = dataset(args.train, args.size, dtype=np.float64)
    x = pixels.float()
    raw = dataset(args.train, raw=True)[0] if args.translate else None
    val, train = split_indices(len(y))
    labels = y[val].numpy()
    preset = ROOT / "03_实验与结果/results/bench"
    released_model = load_model(str(preset / "cifar_live_20261202/cifar_retrained_int8.h"), str(ROOT))
    released_head = load_head(preset / "cifar_quadrants_20261203/cifar8_quadrants.npz")
    if args.size == 8:
        samples = np.asarray(released_model.test_inputs, dtype=np.int8).reshape(-1, 8, 8, 16)
        builtin = (samples[:, :, :, :3].transpose(0, 3, 1, 2) / 127, np.asarray(released_model.labels))
        released_inputs = pixels[val]
    else:
        builtin = (pixels[val[:24]].numpy(), labels[:24])
        released_inputs = dataset(args.train, dtype=np.float64)[0][val]
    released = int8_scores(released_inputs, int8_parameters(released_model.graph), released_head).argmax(axis=1)
    print(f"Released model INT8 validation: {(released == labels).sum()}/{len(val)}", flush=True)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True) if args.teacher else None
    summary = []
    changes = []
    for group, initial in enumerate(args.initial, start=1):
        for mode in args.modes:
            name = f"init{group}_{mode}"
            correct, epoch, floating, integer = train_candidate(mode, 20261203 + group, args.epochs, initial,
                pixels, x, y, train, val, args.out / name, builtin, teacher,
                raw=raw, include_mean=args.include_mean, include_centre=args.include_centre)
            is_correct = integer == labels
            summary.append((name, epoch, int((floating == labels).sum()), correct))
            comparisons = [("released", released)]
            for previous in ("frozen", "joint"):
                path = args.out / f"init{group}_{previous}" / "validation.csv"
                if previous != mode and path.is_file():
                    with path.open(encoding="utf-8", newline="") as result:
                        comparisons.append((previous, np.array([int(row["int8_prediction"])
                                                               for row in csv.DictReader(result)])))
            for compared_to, comparison in comparisons:
                was_correct = comparison == labels
                for category in ["all", *range(10)]:
                    subset = np.ones(len(val), dtype=bool) if category == "all" else labels == category
                    fixed = np.count_nonzero(subset & ~was_correct & is_correct)
                    missed = np.count_nonzero(subset & was_correct & ~is_correct)
                    changes.append((name, compared_to, category, int(subset.sum()),
                                    int((is_correct & subset).sum()), fixed, missed))
    suffix = "_distilled" if args.modes == ["distilled"] else ""
    write_csv(args.out / f"summary{suffix}.csv", ("model", "epoch", "float_correct", "int8_correct"), summary)
    write_csv(args.out / f"changes{suffix}.csv", ("model", "compared_to", "class", "total", "correct", "fixed", "missed"), changes)
    for name, epoch, floating, integer in sorted(summary, key=lambda row: row[3], reverse=True):
        print(f"{name}: epoch {epoch}, float {floating}/{len(val)}, INT8 {integer}/{len(val)}", flush=True)


if __name__ == "__main__":
    main()
