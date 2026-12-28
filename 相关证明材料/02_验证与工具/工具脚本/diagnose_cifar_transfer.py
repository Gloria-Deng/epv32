"""Measure resolution loss and background sensitivity using paired image views."""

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
from eval_cifar_flip import CLASSES, labels_for_array
from train_cifar_multiview import RELEASE, paired_scores, predictions, read_bundle
from train_cifar_quadrants import split_indices
from train_cifar_retrained import dataset
from train_cifar_teacher import teacher_model


def raw_images(path):
    if path.suffix == ".parquet":
        images, labels = dataset(path, raw=True)
        return images.numpy(), labels.numpy()
    if path.suffix == ".npy":
        images, labels = np.load(path), np.load(labels_for_array(path))
    else:
        with np.load(path) as stored:
            images, labels = stored["images"], stored["labels"]
    return images.transpose(0, 3, 1, 2), labels


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_summary(source, labels, baseline, trial, comparison):
    rows = []
    for index, name in enumerate(CLASSES):
        same_class = labels == index
        if not same_class.any():
            continue
        correct = baseline[same_class] == index
        changed = trial[same_class] == index
        rows.append(dict(source=source, comparison=comparison, category=name, images=int(same_class.sum()),
                         original=int(correct.sum()), changed=int(changed.sum()),
                         lost=int((correct & ~changed).sum()), gained=int((~correct & changed).sum()),
                         changed_label=int((baseline[same_class] != trial[same_class]).sum())))
    return rows


@torch.inference_mode()
def resolution(sources, checkpoint, out):
    model = teacher_model().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    summaries = []
    for path in sources:
        images, labels = raw_images(path)
        raw_prediction, small_prediction = [], []
        for start in range(0, len(images), 256):
            view = images[start:start+256]
            native = torch.from_numpy(np.ascontiguousarray(view)).float() / 127.5 - 1
            small = torch.from_numpy(area_pixels(view, 10)).float() / 127.5 - 1
            restored = F.interpolate(small, size=(32, 32), mode="bilinear", align_corners=False)
            raw_prediction.append(model(native.contiguous(memory_format=torch.channels_last)).argmax(1).numpy())
            small_prediction.append(model(restored.contiguous(memory_format=torch.channels_last)).argmax(1).numpy())
        native = np.concatenate(raw_prediction)
        degraded = np.concatenate(small_prediction)
        summaries.extend(paired_summary(path.stem, labels, native, degraded, "32x32_vs_10x10_then_32x32"))
        table(out / (path.stem + "_resolution.csv"),
              [dict(index=i, label=int(label), original32=int(a), resampled10=int(b))
               for i, (label, a, b) in enumerate(zip(labels, native, degraded, strict=True))])
        print(path.stem, len(labels), int((native == labels).sum()), int((degraded == labels).sum()), flush=True)
    table(out / "resolution_by_class.csv", summaries)


def background(source, out):
    parameters, head = read_bundle(RELEASE)
    with np.load(source) as data:
        labels = data["labels"]
        ids = data["ids"]
        results = {}
        for name in ("images", "same_category_background", "other_category_background"):
            pixels = torch.from_numpy(area_pixels(data[name].transpose(0, 3, 1, 2), 10) / 127.5 - 1)
            _, results[name], _ = predictions(*paired_scores(pixels, parameters, head), 10)
    original, same, other = results.values()
    table(out / "background_by_class.csv",
          paired_summary(source.stem, labels, original, same, "same_category_background")
          + paired_summary(source.stem, labels, original, other, "other_category_background")
          + paired_summary(source.stem, labels, same, other, "matched_replacement_background"))
    table(out / "background_by_image.csv",
          [dict(coco_id=int(i), label=int(label), original=int(a), same_category_background=int(b),
                other_category_background=int(c))
           for i, label, a, b, c in zip(ids, labels, original, same, other, strict=True)])
    print("Background swaps:", len(labels), *[int((y == labels).sum()) for y in (original, same, other)], flush=True)


def fit_resolution_control(train, checkpoint, out, epochs):
    model = teacher_model().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    images, labels = dataset(train, raw=True)
    valid, train_ids = split_indices(len(labels))
    small = torch.cat([torch.from_numpy(area_pixels(batch.numpy(), 10)).float()
                       for batch in images.split(512)])
    sampler = torch.Generator().manual_seed(20261205)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.001)
    best = None
    file = out / "matched_teacher.pt"
    for epoch in range(1, epochs+1):
        model.train()
        for ids in train_ids[torch.randperm(len(train_ids), generator=sampler)].split(256):
            x = images[ids].float()
            compressed = torch.rand(len(ids), generator=sampler) < .5
            x[compressed] = F.interpolate(small[ids[compressed]], size=(32, 32),
                                          mode="bilinear", align_corners=False)
            mirror = torch.rand(len(ids), generator=sampler) < .5
            x[mirror] = x[mirror].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            prediction = model((x / 127.5 - 1).contiguous(memory_format=torch.channels_last))
            F.cross_entropy(prediction, labels[ids]).backward()
            optimizer.step()
        model.eval()
        totals = []
        with torch.inference_mode():
            for reduced in (False, True):
                correct = 0
                for ids in valid.split(256):
                    x = (F.interpolate(small[ids], size=(32, 32), mode="bilinear", align_corners=False)
                         if reduced else images[ids].float())
                    correct += int((model((x / 127.5-1).contiguous(memory_format=torch.channels_last)).argmax(1)
                                    == labels[ids]).sum())
                totals.append(correct)
        rank = (min(totals), sum(totals))
        if best is None or rank > best:
            best = rank
            torch.save(model.state_dict(), file)
        print("Matched resolution epoch", epoch, totals, flush=True)
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--matched-train", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sources:
        checkpoint = args.teacher
        if args.matched_train:
            checkpoint = fit_resolution_control(args.matched_train, checkpoint, args.out, args.epochs)
        resolution(args.sources, checkpoint, args.out)
    if args.background:
        background(args.background, args.out)


if __name__ == "__main__":
    main()
