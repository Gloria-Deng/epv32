"""Build one-pass replay inputs and compare each camera, direction, and class on the board."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_rows(metadata, cohorts, modes, collection, order):
    for name in modes:
        collection.append(cohorts[name])
        for item in metadata:
            order.append(dict(source=item["source"], group=item["group"], photo=item["photo"],
                              direction=item.get("direction", ""), view=name, label=item["label"]))


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    collection, order = [], []
    for data in args.fixed:
        metadata = read(data / "photos.csv")
        with np.load(data / "views.npz") as cohorts:
            source_rows(metadata, cohorts, ("context", "rect_room"), collection, order)
    for item in args.external:
        source, path = item.split("=", 1)
        path = Path(path)
        metadata = [row | {"source": source} for row in read(path / "evaluation.csv")]
        with np.load(path / "evaluation.npz") as cohorts:
            modes = {
                "UAV": ("context", "detail"),
                "UAV_marked": ("marked", "aligned"),
                "KITTI": ("context", "detail", "marked", "top_band_soft", "bottom_band_soft"),
            }[source]
            source_rows(metadata, cohorts, modes, collection, order)
    with np.load(args.cifar) as data:
        metadata = [dict(source="CIFAR10.2", group="test", photo=f"{i:04d}", label=str(label))
                    for i, label in enumerate(data["labels"])]
        source_rows(metadata, data, ("images",), collection, order)
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(collection),
                        labels=[int(x["label"]) for x in order])
    write(args.out / "photo_order.csv", order)


def analyze(args):
    args.out.mkdir(parents=True, exist_ok=True)
    order = read(args.data / "photo_order.csv")
    first = read(args.reference)
    columns = [key for key in first[0] if key.startswith("final_")
               and key.removeprefix("final_") not in ("prediction", "automobile", "truck")]
    summary, pictures = [], []
    for mode in args.test:
        name, path = mode.split("=", 1)
        second = read(path)
        groups = defaultdict(list)
        for photo, old, new in zip(order, first, second, strict=True):
            if photo["label"] != old["label"] or old["label"] != new["label"]:
                raise ValueError(f"Input order differs for {photo['photo']}")
            if old["inference_count"] != "1" or new["inference_count"] != "1":
                raise ValueError(f"Expected one inference for {photo['photo']}")
            if old["conv2_cycles"] != "29579" or new["conv2_cycles"] != "29579":
                raise ValueError(f"Unexpected second convolution cost for {photo['photo']}")
            if [old[key] for key in columns] != [new[key] for key in columns]:
                raise ValueError(f"Other classification rows differ for {photo['photo']}")
            origin, target = old["final_prediction"], new["final_prediction"]
            good, right = origin == photo["label"], target == photo["label"]
            entry = dict(**photo, model=name, previous=origin, predicted=target, correct=int(right),
                         old_cycles=old["image_cycles"], new_cycles=new["image_cycles"])
            pictures.append(entry)
            metric = (good, right, int(new["image_cycles"]))
            source, view = photo["source"], photo["view"]
            for region in (photo["group"], "all"):
                for category in (photo["label"], "all"):
                    groups[source, region, view, "all", category].append(metric)
                    if photo["direction"]:
                        groups[source, region, view, photo["direction"], category].append(metric)
        for (source, group, view, direction, label), rows in sorted(groups.items()):
            summary.append(dict(model=name, source=source, group=group, view=view, direction=direction,
                                label=label, photos=len(rows),
                                before=sum(old for old, _, _ in rows), after=sum(right for _, right, _ in rows),
                                repaired=sum(not old and right for old, right, _ in rows),
                                lost=sum(old and not right for old, right, _ in rows),
                                mean_cycles=round(mean(cycles for _, _, cycles in rows), 3)))
    write(args.out / "board_by_group.csv", summary)
    write(args.out / "board_per_photo.csv", pictures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("--fixed", type=Path, nargs="+", required=True)
    stage.add_argument("--external", nargs="+", metavar="NAME=DIRECTORY", required=True)
    stage.add_argument("--cifar", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--data", type=Path, required=True)
    compare.add_argument("--test", nargs="+", metavar="MODEL=CAPTURE", required=True)
    for command in (stage, compare):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else analyze)(args)


if __name__ == "__main__":
    main()
