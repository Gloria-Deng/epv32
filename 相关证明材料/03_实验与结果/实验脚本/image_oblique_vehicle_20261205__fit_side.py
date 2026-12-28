"""Select framing and test whether side-view recordings improve the same network."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from framing import RULES
from prepare_oblique import HELD_SITES


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_aerial_vehicle_20261205"))
from prepare_aerial import read, write
from train_aerial import arrays, ground_data, measure, train
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_cifar_transfer import pixels
from diagnose_cifar_transfer import raw_images


def compare_framing(folder, start):
    metadata = read(folder / "photos.csv")
    base = read_bundle(start)
    main = np.array([row["source"] == "UAVDT side main" for row in metadata])
    measurements = []
    for name in RULES:
        images, target = arrays(folder / "inputs.npz", name)
        labels = target.numpy()
        result = int8_scores(images, *base).argmax(1)
        good = result == labels
        centre = np.array([int(row[f"{name}_center_correct"]) for row in metadata])
        rate = np.mean([good[main & (labels == label)].mean() for label in (1, 9)
                        if np.any(main & (labels == label))])
        measurements.append(dict(mode=name, main_photos=int(main.sum()), main_correct=int(good[main].sum()),
                                 main_center=int(centre[main].sum()), main_balanced=float(rate),
                                 truck_main=int(good[main & (labels == 9)].sum()),
                                 truck_main_photos=int((main & (labels == 9)).sum()),
                                 all_photos=len(labels), all_correct=int(good.sum()), all_center=int(centre.sum())))
    order = lambda row: (row["main_balanced"], row["main_correct"], row["main_center"])
    return measurements, max(measurements, key=order)


def prepare_validation(args, framing):
    automatic, labels = arrays(args.side_dev / "inputs.npz", framing)
    photos = read(args.side_dev / "photos.csv")
    main = torch.tensor([row["source"] == "UAVDT side main" for row in photos], dtype=torch.bool)
    side_marked = arrays(args.side_dev / "inputs.npz", "marked")
    roads = arrays(args.road / "development.npz", "images")
    cifar, target = raw_images(args.cifar_development)
    prior_views = arrays(args.previous_dev / "inputs.npz", "zoom76_20")
    return dict(air=(automatic[main], labels[main]), marked=side_marked, road=roads,
                cifar=(pixels(cifar, 12), torch.from_numpy(target).long()), earlier_air=prior_views)


def aerial_data(path):
    marked, labels = arrays(path / "inputs.npz", "marked")
    jitter, _ = arrays(path / "inputs.npz", "jitter")
    return torch.stack((marked, jitter)), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("previous-train", "previous-dev", "side-train", "side-dev", "road", "cifar-training",
                 "cifar-development", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--extra-side", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    tested, picked = compare_framing(args.side_dev, args.start[0])
    write(args.out / "framing_development.csv", tested)
    write(args.out / "framing_choice.csv", [picked])
    print("Development framing choice", picked, flush=True)
    validation = prepare_validation(args, picked["mode"])
    previous, original_labels = aerial_data(args.previous_train)
    side, side_labels = aerial_data(args.side_train)
    groups = read(args.side_train / "photos.csv")
    kept = torch.tensor([row["group"][:3] not in HELD_SITES for row in groups], dtype=torch.bool)
    side, side_labels = side[:, kept], side_labels[kept]
    expanded = torch.cat((previous, side, side), dim=1), torch.cat((original_labels, side_labels, side_labels))
    ground = ground_data(args)
    calibration = torch.cat((previous[0], side[0], ground[0][::3]))
    arms = (("control", (previous, original_labels)), ("side", expanded))
    if args.extra_side:
        extra, extra_labels = aerial_data(args.extra_side)
        enlarged = torch.cat((expanded[0], extra, extra), dim=1), torch.cat((expanded[1], extra_labels, extra_labels))
        arms = (("extra_side", enlarged),)
    history, selected, original = [], [], []
    for seed, start in enumerate(args.start, 20261273):
        reference = measure(read_bundle(start), validation)
        original.append(dict(start=start.name, **reference))
        for name, data in arms:
            records, choice = train(start, seed, name, (*data, ground), validation, calibration,
                                    reference, args.epochs, args.out)
            history.extend(records)
            selected.append(choice)
    write(args.out / "initial_development.csv", original)
    write(args.out / "training_development.csv", history)
    write(args.out / "training_selection.csv", selected)


if __name__ == "__main__":
    main()
