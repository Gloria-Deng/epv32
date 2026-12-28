"""Choose a second, closer vehicle view on development sequences only."""

import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
AERIAL = ROOT / "03_实验与结果/results/bench/image_aerial_vehicle_20261205"
sys.path[:0] = [str(AERIAL), str(ROOT / "tools")]
from prepare_aerial import (LOCATOR, ReferenceLocator, aerial_detail, centered_box,
                            decoded_rgb, read, visdrone_sources, write)
from eval_cifar_flip import array_batches, image_reference


def offset(box):
    return (box[0] - .5) ** 2 + (box[1] - .5) ** 2


def requires_zoom(box, rule):
    return box[4] < float(rule["confidence"]) or offset(box) > float(rule["radius"]) ** 2


def switch_box(original, closer):
    return closer[4] >= .20 and (original[4] < .20 or offset(closer) < offset(original))


def predict(images, labels, bundle):
    size, infer = image_reference(bundle, verify=True)
    return np.concatenate([infer(x).argmax(1) for x, _ in array_batches(images, labels, None, size)])


def candidates():
    for method, extents in (("detector", (.60, .46)), ("center", (.36, .50))):
        for zoom in extents:
            for confidence in (.20, .28, .36):
                for radius in (.16, .22):
                    yield dict(method=method, zoom=zoom, confidence=confidence, radius=radius)


def center_patch(photo, extent):
    return aerial_detail(photo, (.5, .5, extent, extent, 1.), .20)


def examine(args, locator):
    metadata = read(args.development)
    ids = {row["photo"] for row in metadata}
    records = {}
    with ZipFile(args.visdrone) as archive:
        for path, _, _, _ in visdrone_sources(archive):
            name = PurePosixPath(path).name
            if name not in ids:
                continue
            with Image.open(BytesIO(archive.read(path))) as stored:
                photo = decoded_rgb(stored)
                photo.load()
            estimates = [centered_box(locator, photo, zoom) for zoom in (.76, .60, .46)]
            crops = [aerial_detail(photo, box, .20) for box in estimates]
            crops.extend(center_patch(photo, extent) for extent in (.36, .50))
            records[name] = estimates, crops
    labels = np.asarray([int(row["label"]) for row in metadata])
    examples = [records[row["photo"]] for row in metadata]
    frames = [np.stack([crops[i] for _, crops in examples]) for i in range(5)]
    predicted = [predict(images, labels, args.model) for images in frames]
    decisions = []
    before = predicted[0]
    for rule in candidates():
        attempt = np.asarray([requires_zoom(boxes[0], rule) for boxes, _ in examples])
        if rule["method"] == "detector":
            closer = 1 if rule["zoom"] == .60 else 2
            changed = np.asarray([switch_box(boxes[0], boxes[closer]) for boxes, _ in examples]) & attempt
        else:
            closer = 3 if rule["zoom"] == .36 else 4
            changed = attempt
        picked = np.where(changed, predicted[closer], before)
        good = picked == labels
        old_good = before == labels
        cars, trucks = labels == 1, labels == 9
        balanced_change = np.mean([good[group].mean() - old_good[group].mean() for group in (cars, trucks)])
        decision = dict(**rule, images=len(labels),
                        second_localizations=int(attempt.sum()) if rule["method"] == "detector" else 0,
                        changed_views=int(changed.sum()), before=int(old_good.sum()), after=int(good.sum()),
                        before_car=int(old_good[cars].sum()), after_car=int(good[cars].sum()),
                        before_truck=int(old_good[trucks].sum()), after_truck=int(good[trucks].sum()),
                        balanced_change=float(balanced_change))
        decisions.append(decision)
    selected = max(decisions, key=lambda row: (row["balanced_change"], row["after"], -row["second_localizations"]))
    write(args.out / "zoom_development.csv", decisions)
    write(args.out / "zoom_choice.csv", [selected])
    print("Selected aerial framing", selected, flush=True)


def freeze_inputs(args, locator):
    rule = read(args.choice)[0]
    source = read(args.holdout / "photos.csv")
    with np.load(args.holdout / "inputs.npz") as inputs:
        frames = {name: inputs[name] for name in ("current", "selected", "marked")}
        labels = inputs["labels"]
    changes = []
    for row in source:
        with Image.open(args.holdout / "photos" / row["photo"]) as stored:
            photo = decoded_rgb(stored)
            photo.load()
        started = perf_counter()
        original = centered_box(locator, photo, .76)
        fallback = requires_zoom(original, rule)
        called = fallback and rule["method"] == "detector"
        if fallback and rule["method"] == "center":
            crop = center_patch(photo, float(rule["zoom"]))
            changed = True
        elif called:
            closer = centered_box(locator, photo, float(rule["zoom"]))
            chosen = closer if switch_box(original, closer) else original
            crop = aerial_detail(photo, chosen, .20)
            changed = chosen != original
        else:
            crop = aerial_detail(photo, original, .20)
            changed = False
        changes.append(crop)
        row["extra_location"] = int(called)
        row["zoomed"] = int(changed)
        row["aerial_host_ms"] = round((perf_counter() - started) * 1000, 4)
    frames["zoomed"] = np.stack(changes)
    pixels = np.concatenate(list(frames.values()))
    np.savez_compressed(args.out / "images.npz", images=pixels, labels=np.tile(labels, len(frames)))
    order = [dict(**row, view=view) for view in frames for row in source]
    write(args.out / "photo_order.csv", order)
    print("Held photos", len(source), "zoomed", sum(int(row["zoomed"]) for row in source), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("choose")
    train.add_argument("--development", type=Path, required=True)
    train.add_argument("--visdrone", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    held = commands.add_parser("holdout")
    held.add_argument("--holdout", type=Path, required=True)
    held.add_argument("--choice", type=Path, required=True)
    for command in (train, held):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    (examine if args.command == "choose" else freeze_inputs)(args, detector)


if __name__ == "__main__":
    main()
