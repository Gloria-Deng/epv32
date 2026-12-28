"""Separate tighter framing from the detail discarded in the A2D2 thumbnails."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from board_balanced import CLASSES, load_csv, read_dataset, save_csv
from prepare_a2d2 import BUCKET, SIZE, primary_vehicle, request
from road_crop import pixels


VIEWS = ("ordinary", "zoom_from_thumbnail", "zoom_from_original")


def views(row, thumbnail, cache):
    (x, y, width, height), label, _ = primary_vehicle(row["annotation"], cache)
    if label != int(row["label"]):
        raise ValueError(f"Vehicle label changed for {row['photo']}")
    crop_size = SIZE[1]
    left = (SIZE[0]-crop_size)/2
    side = min(crop_size, 1.45*max(width, height))
    x0 = min(max(x+(width-side)/2, left), left+crop_size-side)
    y0 = min(max(y+(height-side)/2, 0), crop_size-side)
    original = (x0, y0, x0+side, y0+side)
    miniature = tuple((edge-origin)*32/crop_size for edge, origin in zip(original, (left, 0, left, 0)))
    payload = request(BUCKET+"/"+quote(row["photo"]))
    with Image.open(BytesIO(payload)) as image:
        rgb = image.convert("RGB")
        np.testing.assert_array_equal(pixels(rgb, (left, 0, left+crop_size, crop_size)), thumbnail)
        return pixels(Image.fromarray(thumbnail), miniature), pixels(rgb, original)


def prepare(args):
    rows = load_csv(args.a2d2/"a2d2_photos.csv")
    thumbnails, labels = read_dataset(args.a2d2/"a2d2.npz")
    np.testing.assert_array_equal([int(row["label"]) for row in rows], labels)
    with ThreadPoolExecutor(max_workers=20) as pool:
        zoomed = list(pool.map(partial(views, cache=args.a2d2/"boxes"), rows, thumbnails))
    coarse, original = zip(*zoomed, strict=True)
    np.savez_compressed(args.out/"paired.npz", images=np.concatenate((thumbnails, coarse, original)),
                        labels=np.tile(labels, len(VIEWS)))
    print("Paired inputs", len(rows), "photos,", len(VIEWS), "views each", flush=True)


def summarize(args):
    rows = load_csv(args.a2d2/"a2d2_photos.csv")
    labels = np.array([int(row["label"]) for row in rows])
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups["all"].append(index)
        groups[CLASSES[labels[index]]].append(index)
        groups[row["sequence"]].append(index)
        if float(row["area"]) <= .075:
            groups["small "+CLASSES[labels[index]]].append(index)
    summary = []
    for source in args.capture:
        board = load_csv(source)
        np.testing.assert_array_equal([int(row["label"]) for row in board], np.tile(labels, len(VIEWS)))
        predictions = np.asarray([int(row["final_prediction"]) for row in board]).reshape(len(VIEWS), -1)
        correct = predictions == labels
        for name, indices in groups.items():
            before, coarse, detailed = correct[:, indices]
            summary.append(dict(model=source.stem, group=name, photos=len(indices),
                                ordinary=int(before.sum()), zoom_from_thumbnail=int(coarse.sum()),
                                zoom_from_original=int(detailed.sum()),
                                framing_gained=int((~before & coarse).sum()),
                                framing_lost=int((before & ~coarse).sum()),
                                detail_gained=int((~coarse & detailed).sum()),
                                detail_lost=int((coarse & ~detailed).sum())))
        for photo, image_scores in zip(rows, predictions.T, strict=True):
            photo.update({source.stem+"_"+view: CLASSES[score]
                          for view, score in zip(VIEWS, image_scores, strict=True)})
    save_csv(args.out/"detail_by_group.csv", summary)
    save_csv(args.out/"detail_per_photo.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, command in (("prepare", prepare), ("summarize", summarize)):
        mode = modes.add_parser(name)
        mode.add_argument("--a2d2", type=Path, required=True)
        mode.add_argument("--out", type=Path, required=True)
        mode.set_defaults(command=command)
        if name == "summarize":
            mode.add_argument("--capture", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.command(args)


if __name__ == "__main__":
    main()
