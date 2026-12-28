"""Train and compare CIFAR-10 input sizes with the same two-convolution model."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.nn import functional as F

from train_cifar_int8 import build_model, downsample, export_header, forward_int8, make_int8_model


def dataset(path, size=8, dtype=np.float32, *, raw=False):
    inputs, labels = [], []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=512, columns=["img", "label"]):
        pixels = []
        for row in batch.column("img").to_pylist():
            with Image.open(BytesIO(row["bytes"])) as photo:
                pixels.append(np.asarray(photo.convert("RGB")).transpose(2, 0, 1))
        rgb = np.stack(pixels)
        inputs.append(rgb if raw else downsample(rgb, size).astype(dtype, copy=False))
        labels.extend(batch.column("label").to_pylist())
    return torch.from_numpy(np.concatenate(inputs)), torch.tensor(labels)


def predictions(net, x):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(inputs).argmax(1) for inputs in x.split(512)])


def accuracy(net, x, y):
    return float((predictions(net, x) == y).sum()) / len(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="official training split as parquet")
    parser.add_argument("test", nargs="?", type=Path, help="official test split as parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(8, 12), default=8)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="evaluate previously trained weights")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, help="change training randomness while keeping the same split")
    args = parser.parse_args()
    if (args.test is None) != args.validation_only:
        parser.error("provide the test parquet, or use --validation-only without it")
    args.out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.manual_seed(20261202)
    exact_pixels = args.validation_only or args.size != 8
    pixels, y = dataset(args.train, args.size, np.float64 if exact_pixels else np.float32)
    x = pixels.float()
    shuffle = torch.randperm(len(y))
    validation, train = shuffle[:4000], shuffle[4000:]
    if args.seed is not None:
        torch.manual_seed(args.seed)
    net = build_model()
    best = 0.0
    best_epoch = 0
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00015)
    checkpoint = args.checkpoint or args.out / "cifar_retrained.pt"
    if args.checkpoint is None:
        started = perf_counter()
        for epoch in range(1, args.epochs + 1):
            net.train()
            for idx in train[torch.randperm(len(train))].split(256):
                images, targets = x[idx], y[idx]
                mirror = torch.rand(len(idx)) < 0.5
                images[mirror] = images[mirror].flip(-1)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(net(images), targets).backward()
                optimizer.step()
            schedule.step()
            val_accuracy = accuracy(net, x[validation], y[validation])
            if val_accuracy > best:
                best, best_epoch = val_accuracy, epoch
                torch.save(net.state_dict(), checkpoint)
            print(f"Epoch {epoch:2d}, validation {val_accuracy:.4f}, best {best:.4f}", flush=True)
        print(f"Epoch selected {best_epoch}, training seconds {perf_counter() - started:.1f}", flush=True)

    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    net.eval()
    params = make_int8_model(net, pixels[train[:2048]].numpy(),
                             input_scale=1/127 if args.size == 12 else None)
    if args.validation_only:
        evaluation_x, evaluation_y = pixels[validation], y[validation]
    else:
        evaluation_x, evaluation_y = dataset(args.test, args.size, np.float64 if exact_pixels else np.float32)
    float_prediction = predictions(net, evaluation_x.float()).numpy()
    logits = np.concatenate([forward_int8(batch.numpy(), params) for batch in evaluation_x.split(256)])
    int8_prediction = logits.argmax(1)
    labels = evaluation_y.numpy()
    split = "validation" if args.validation_only else "test"
    print(f"{split} float {(float_prediction == labels).mean():.6f}, "
          f"{split} INT8 {(int8_prediction == labels).mean():.6f}", flush=True)
    if args.validation_only:
        with (args.out / "validation.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["index", "label", "float_prediction", "int8_prediction",
                             *(f"score_{index}" for index in range(10))])
            writer.writerows((index, label, floating, integer, *scores)
                             for index, label, floating, integer, scores in
                             zip(validation.tolist(), labels, float_prediction, int8_prediction, logits))
    count = 2 if args.size == 12 else 24
    samples = evaluation_x[:count].numpy()
    first, activations = forward_int8(samples, params, want_layers=True)
    export_header(params, samples, labels[:count], first, activations,
                  output=args.out / "cifar_retrained_int8.h")


if __name__ == "__main__":
    main()
