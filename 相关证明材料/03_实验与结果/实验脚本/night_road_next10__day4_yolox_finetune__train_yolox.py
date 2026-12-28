#!/usr/bin/env python3
"""Fine-tune the deployed fused YOLOX-Nano on verified night and MIO full images."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
YOLOX_ROOT = Path("E:/codexproject/YOLOX")
DATA = Path("E:/codexproject/epv32_yolox_night_20261207")
sys.path[:0] = [str(YOLOX_ROOT), "E:/codexproject/yolox_deps"]
from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
from yolox.utils.model_utils import fuse_model

SIDE = 416
EXTENT = 0.76
STRIDES = (8, 16, 32)
VEHICLES = (2, 5, 7)
SEED = 20261207


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_model():
    return YOLOX(
        YOLOPAFPN(0.33, 0.25, in_channels=[256, 512, 1024], depthwise=True),
        YOLOXHead(80, 0.25, in_channels=[256, 512, 1024], depthwise=True))


def load_labels(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            class_id, cx, cy, width, height = line.split()
            rows.append((int(class_id), float(cx), float(cy), float(width), float(height)))
    return rows


def crop_box(width, height, rng=None):
    side = int(round(EXTENT * min(width, height)))
    if rng is None:
        left = (width - side) // 2
        top = (height - side) // 2
    else:
        left = int(rng.integers(0, width - side + 1))
        top = int(rng.integers(0, height - side + 1))
    return left, top, left + side, top + side


def make_sample(row, rng=None):
    with Image.open(row["image_path"]) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    crop = crop_box(width, height, rng)
    image = image.crop(crop).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    blob = np.asarray(image)[:, :, ::-1].transpose(2, 0, 1).copy().astype(np.float32)
    labels = load_labels(row["label_path"])
    objects = []
    crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
    for class_id, cx, cy, box_width, box_height in labels:
        left = cx * width - box_width * width / 2
        top = cy * height - box_height * height / 2
        right = left + box_width * width
        bottom = top + box_height * height
        visible_left, visible_top = max(left, crop[0]), max(top, crop[1])
        visible_right, visible_bottom = min(right, crop[2]), min(bottom, crop[3])
        if visible_right <= visible_left or visible_bottom <= visible_top:
            continue
        visible_area = (visible_right - visible_left) * (visible_bottom - visible_top)
        if visible_area < 0.20 * box_width * box_height * width * height:
            continue
        out_width = (visible_right - visible_left) * SIDE / crop_width
        out_height = (visible_bottom - visible_top) * SIDE / crop_height
        if min(out_width, out_height) < 2:
            continue
        out_cx = (visible_left - crop[0] + (visible_right - visible_left) / 2) * SIDE / crop_width
        out_cy = (visible_top - crop[1] + (visible_bottom - visible_top) / 2) * SIDE / crop_height
        objects.append((class_id, out_cx, out_cy, out_width, out_height))
    return blob, objects


def collate(rows, rng):
    samples = [make_sample(row, rng) for row in rows]
    max_objects = max(max(len(objects) for _, objects in samples), 1)
    blobs, targets = [], []
    for blob, objects in samples:
        blobs.append(blob)
        target = np.zeros((max_objects, 5), dtype=np.float32)
        for index, (class_id, cx, cy, width, height) in enumerate(objects[:max_objects]):
            target[index] = (class_id, cx, cy, width, height)
        targets.append(target)
    return torch.from_numpy(np.stack(blobs)), torch.from_numpy(np.stack(targets))


def grids():
    output = []
    for stride in STRIDES:
        count = SIDE // stride
        y, x = np.indices((count, count))
        output.append((np.stack((x, y), axis=-1).reshape(-1, 2), np.full((count * count, 1), stride, dtype=np.float32)))
    return output


GRIDS = grids()


def iou_xywh(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    intersection = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.


def candidate_boxes(raw):
    kind = raw[:, 5:].argmax(axis=1)
    confidence = raw[:, 4] * raw[np.arange(len(raw)), 5 + kind]
    keep = np.isin(kind, VEHICLES) & (confidence >= 0.10)
    boxes = []
    offset = 0
    for grid, stride in GRIDS:
        count = len(grid)
        part = raw[offset:offset + count]
        centers = (part[:, :2] + grid) * stride
        width_height = np.exp(part[:, 2:4]) * stride
        boxes.append(np.column_stack((centers - width_height / 2, width_height)))
        offset += count
    return np.concatenate(boxes)[keep], confidence[keep]


def validate(model, rows):
    model.eval()
    model.head.decode_in_inference = False
    stats = defaultdict(lambda: dict(objects=0, recalled=0, car_objects=0, car_recalled=0, truck_objects=0, truck_recalled=0))
    with torch.no_grad():
        for row in rows:
            blob, objects = make_sample(row)
            output = model(torch.from_numpy(blob[None])).numpy()[0]
            boxes, confidence = candidate_boxes(output)
            source = row["source"]
            for class_id, cx, cy, width, height in objects:
                if class_id not in {0, 7}:
                    continue
                target = (cx - width / 2, cy - height / 2, width, height)
                best = max((iou_xywh(box, target) for box in boxes), default=0.)
                stats[source]["objects"] += 1
                stats[source]["recalled"] += int(best >= 0.50)
                if class_id == 0:
                    stats[source]["car_objects"] += 1
                    stats[source]["car_recalled"] += int(best >= 0.50)
                else:
                    stats[source]["truck_objects"] += 1
                    stats[source]["truck_recalled"] += int(best >= 0.50)
    result = {}
    for source, values in stats.items():
        result[source] = {**values,
                          "recall": values["recalled"] / values["objects"] if values["objects"] else 0.,
                          "car_recall": values["car_recalled"] / values["car_objects"] if values["car_objects"] else 0.,
                          "truck_recall": values["truck_recalled"] / values["truck_objects"] if values["truck_objects"] else 0.}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    rows = read_csv(DATA / "manifest.csv")
    train_rows = [row for row in rows if row["split"] == "train"]
    dev_rows = [row for row in rows if row["split"] == "dev"]
    train_mio = [row for row in train_rows if row["source"] == "mio"]
    train_traffic = [row for row in train_rows if row["source"] == "traffic"]

    checkpoint = torch.load(HERE / "base_fused.pt", map_location="cpu", weights_only=False)
    model = fuse_model(build_model())
    model.load_state_dict(checkpoint["state_dict"], assign=True)
    for parameter in model.backbone.backbone.parameters():
        parameter.requires_grad = False
    model.head.use_l1 = False
    model.head.decode_in_inference = False
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=1e-4)

    baseline = validate(model, dev_rows)
    logs = []
    best_score = None
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_rows = train_mio + train_traffic + train_traffic
        random.shuffle(epoch_rows)
        model.train()
        total_loss = 0.
        total_batches = 0
        epoch_started = time.perf_counter()
        for start in range(0, len(epoch_rows), args.batch_size):
            batch_rows = epoch_rows[start:start + args.batch_size]
            blobs, targets = collate(batch_rows, rng)
            optimizer.zero_grad(set_to_none=True)
            losses = model(blobs, targets)
            loss = losses["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            optimizer.step()
            total_loss += float(loss.detach())
            total_batches += 1
            if total_batches % 25 == 0:
                print(f"epoch {epoch} batch {total_batches}/{math.ceil(len(epoch_rows) / args.batch_size)} loss={total_loss / total_batches:.4f}", flush=True)
        metrics = validate(model, dev_rows)
        traffic_recall = metrics.get("traffic", {}).get("recall", 0.)
        mio_recall = metrics.get("mio", {}).get("recall", 0.)
        eligible = traffic_recall > baseline.get("traffic", {}).get("recall", 0.) and mio_recall >= baseline.get("mio", {}).get("recall", 0.)
        score = (traffic_recall, mio_recall)
        if eligible and (best_score is None or score > best_score):
            best_score = score
            best_epoch = epoch
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, metrics=metrics), args.out / "best.pt")
        torch.save(dict(state_dict=model.state_dict(), epoch=epoch, metrics=metrics), args.out / f"epoch_{epoch}.pt")
        log = dict(epoch=epoch, batches=total_batches, mean_loss=total_loss / total_batches,
                   traffic_recall=traffic_recall, mio_recall=mio_recall,
                   traffic_car_recall=metrics.get("traffic", {}).get("car_recall", 0.),
                   traffic_truck_recall=metrics.get("traffic", {}).get("truck_recall", 0.),
                   eligible=eligible, epoch_seconds=time.perf_counter() - epoch_started)
        logs.append(log)
        write_csv(args.out / "training_log.csv", logs)
        print(json.dumps(log, ensure_ascii=False), flush=True)
    result = dict(seed=SEED, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                  threads=args.threads, train_images=len(train_rows), train_mio=len(train_mio), train_traffic=len(train_traffic),
                  traffic_oversample=2, frozen="CSPDarknet backbone", trainable_parameters=sum(p.numel() for p in trainable),
                  baseline=baseline, best_epoch=best_epoch, best_score=best_score,
                  elapsed_seconds=time.perf_counter() - started)
    (args.out / "training_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
