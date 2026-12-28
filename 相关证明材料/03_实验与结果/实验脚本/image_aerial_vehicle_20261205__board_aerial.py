"""Compare vehicle framing and integer classification on the same board inputs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from prepare_aerial import read, write


def prepare(args):
    stacks, order = [], []
    for directory in args.aerial:
        entries = read(directory / "photos.csv")
        with np.load(directory / "inputs.npz") as data:
            for view in ("current", "selected", "marked"):
                stacks.append(data[view])
                order.extend(dict(source=row["source"], group=row["group"], photo=row["photo"],
                                  track=row.get("track", ""), camera=row["camera"], view=view,
                                  label=row["label"], current_center=row["current_center_correct"],
                                  selected_center=row["selected_center_correct"]) for row in entries)
    for directory in args.road:
        with np.load(directory / "views.npz") as data:
            stacks.append(data["rect_room"])
        for row in read(directory / "photos.csv"):
            order.append(dict(source=row["source"], group=row["group"], photo=row["photo"],
                              track="", camera="ground", view="ground", label=row["label"],
                              current_center="", selected_center=""))
    if args.cifar:
        with np.load(args.cifar) as data:
            stacks.append(data["images"])
            order.extend(dict(source="CIFAR10.2", group="test", photo=str(i), track="", camera="ground",
                              view="ground", label=int(label), current_center="", selected_center="")
                         for i, label in enumerate(data["labels"]))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(stacks),
                        labels=[int(row["label"]) for row in order])
    write(args.out / "photo_order.csv", order)


def board_rows(capture, order):
    for photo, output in zip(order, read(capture), strict=True):
        if photo["label"] != output["label"] or output["inference_count"] != "1":
            raise ValueError(f"Unexpected board input or inference count for {photo['photo']}")
        yield photo, output


def compare(args):
    order = read(args.data / "photo_order.csv")
    reference = dict(((photo["source"], photo["group"], photo["photo"], photo["view"]), output)
                     for photo, output in board_rows(args.reference, order))
    summary, pictures = [], []
    comparisons = [("current_weights", args.reference)]
    comparisons.extend(item.split("=", 1) for item in args.test)
    for name, capture in comparisons:
        groups = defaultdict(list)
        for photo, new in board_rows(capture, order):
            is_aerial = photo["view"] != "ground"
            key = photo["source"], photo["group"], photo["photo"]
            old = reference[(*key, "current" if is_aerial else "ground")]
            same_view = reference[(*key, photo["view"])]
            previous = old["final_prediction"]
            ground_truth = photo["label"]
            predicted = new["final_prediction"]
            record = dict(**photo, model=name, before=previous, same_view=same_view["final_prediction"],
                          after=predicted, old_conv2=int(old["conv2_cycles"]),
                          conv2=int(new["conv2_cycles"]), old_cycles=int(old["image_cycles"]),
                          cycles=int(new["image_cycles"]))
            pictures.append(record)
            result = (previous == ground_truth, predicted == ground_truth,
                      int(old["image_cycles"]), int(new["image_cycles"]), int(new["conv2_cycles"]))
            for region in ("all", photo["camera"], photo["group"]):
                for label in ("all", ground_truth):
                    groups[photo["source"], region, photo["view"], label].append(result)
        for (source, group, view, label), rows in sorted(groups.items()):
            summary.append(dict(model=name, source=source, group=group, view=view, label=label,
                                photos=len(rows), before=sum(old for old, *_ in rows),
                                after=sum(row[1] for row in rows),
                                repaired=sum(not old and new for old, new, *_ in rows),
                                lost=sum(old and not new for old, new, *_ in rows),
                                old_cycles=round(mean(row[2] for row in rows), 3),
                                new_cycles=round(mean(row[3] for row in rows), 3),
                                conv2_cycles=round(mean(row[4] for row in rows), 3)))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "board_by_group.csv", summary)
    write(args.out / "board_per_photo.csv", pictures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("--aerial", type=Path, nargs="+", required=True)
    stage.add_argument("--road", type=Path, nargs="+", default=[])
    stage.add_argument("--cifar", type=Path)
    analyze = commands.add_parser("compare")
    analyze.add_argument("--data", type=Path, required=True)
    analyze.add_argument("--reference", type=Path, required=True)
    analyze.add_argument("--test", nargs="+", required=True)
    for command in (stage, analyze):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else compare)(args)


if __name__ == "__main__":
    main()
