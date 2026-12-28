"""Prepare paired board inputs and report the change at each held-out intersection."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read(args.camera_dir / "evaluation.csv")
    collection, manifest = [], []
    with np.load(args.camera_dir / "evaluation.npz") as data:
        for view in ("automatic", "annotated", "ordinary"):
            collection.append(data[view])
            manifest.extend(dict(source=args.camera_source, group=row["group"], photo=row["photo"],
                                 label=row["label"], view=view) for row in rows)
    if args.road:
        with np.load(args.road) as data:
            raw = data["images"]
        road = read(args.road_manifest)
        indices = [i for i, row in enumerate(road) if row["interior"] == "26"]
        collection.append(raw[indices])
        manifest.extend(dict(source="previous_road", group=road[i]["cohort"], photo=road[i]["photo"],
                             label=road[i]["label"], view="automatic") for i in indices)
    if args.cifar:
        with np.load(args.cifar) as data:
            collection.append(data["images"])
            manifest.extend(dict(source="CIFAR10.2", group="test", photo=str(offset),
                                 label=int(label), view="ordinary")
                            for offset, label in enumerate(data["labels"]))
    labels = np.array([int(row["label"]) for row in manifest])
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(collection), labels=labels)
    write(args.out / "photo_order.csv", manifest)


def compare(args):
    metadata = read(args.data / "photo_order.csv")
    previous = read(args.reference)
    updated = read(args.trial)
    table = []
    for meta, left, right in zip(metadata, previous, updated, strict=True):
        if not meta["label"] == left["label"] == right["label"]:
            raise ValueError(f"Unexpected board input at {meta['photo']}")
        if left["conv2_cycles"] != right["conv2_cycles"]:
            raise ValueError(f"Second-layer cycles differ for {meta['photo']}")
        if not left["inference_count"] == right["inference_count"] == "1":
            raise ValueError(f"Expected one inference for {meta['photo']}")
        table.append(dict(**meta, reference=left["final_prediction"], trial=right["final_prediction"],
                          conv2_cycles=right["conv2_cycles"], reference_cycles=left["image_cycles"],
                          trial_cycles=right["image_cycles"]))

    def segment(row):
        return row["source"], row["view"], row["group"]

    results = []
    for (source, view, group), members in groupby(sorted(table, key=segment), key=segment):
        images = list(members)
        for kind in (None, "1", "3", "5", "9"):
            selected = images if kind is None else [row for row in images if row["label"] == kind]
            if not selected:
                continue
            previous_right = np.array([row["label"] == row["reference"] for row in selected])
            next_right = np.array([row["label"] == row["trial"] for row in selected])
            results.append(dict(source=source, view=view, group=group, label=kind or "all",
                                photos=len(selected), reference_correct=int(previous_right.sum()),
                                trial_correct=int(next_right.sum()), repaired=int((~previous_right & next_right).sum()),
                                lost=int((previous_right & ~next_right).sum()),
                                mean_cycle_change=round(np.mean([int(row["trial_cycles"]) -
                                                                 int(row["reference_cycles"]) for row in selected]), 3)))
    write(args.out, results)
    write(args.out.with_name(args.out.stem + "_per_photo.csv"), table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("camera-dir", "out"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--camera-source", choices=("AAU", "Tallinn"), required=True)
    for name in ("road", "road-manifest", "cifar"):
        prep.add_argument("--" + name, type=Path)
    summary = commands.add_parser("compare")
    for name in ("data", "reference", "trial", "out"):
        summary.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare" and bool(args.road) != bool(args.road_manifest):
        prep.error("provide both --road and --road-manifest")
    (prepare if args.command == "prepare" else compare)(args)


if __name__ == "__main__":
    main()
