"""Compare natural night crops with matched artificial underexposure."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import torch


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_aerial_vehicle_20261205"))
from train_aerial import arrays, ground_data, measure, train
from prepare_aerial import read, write
from diagnose_cifar_transfer import raw_images
from train_cifar_multiview import read_bundle
from train_cifar_transfer import pixels


def darker(signed, factor):
    return (signed + 1) * factor - 1


def exposure_pairs(args):
    common_mark, labels = arrays(args.day_training / "inputs.npz", "marked")
    common_jitter, _ = arrays(args.day_training / "inputs.npz", "jitter")
    common = torch.stack((common_mark, common_jitter))
    real, target = arrays(args.night / "training/inputs.npz", "images")
    generator = torch.Generator().manual_seed(20261291)
    selected = []
    for label in (1, 9):
        pool = torch.where(labels == label)[0]
        selected.append(pool[torch.randperm(len(pool), generator=generator)[:int((target == label).sum())]])
    pick = torch.cat(selected)
    real = torch.cat([real[target == label] for label in (1, 9)])
    target = torch.cat([target[target == label] for label in (1, 9)])
    artificial = darker(common_mark[pick], .45)
    exposure = {"synthetic": torch.stack((artificial, darker(artificial, .78))),
                "real_night": torch.stack((real, darker(real, .78)))}
    return common, labels, exposure, target


def development(args):
    available = read(args.night / "development/order.csv")
    x, y = arrays(args.night / "development/inputs.npz", "images")
    by_mode = {mode: torch.tensor([row["mode"] == mode for row in available])
               for mode in ("marked", "automatic")}
    raw, targets = raw_images(args.cifar_development)
    return dict(air=(x[by_mode["marked"]], y[by_mode["marked"]]),
                marked=(x[by_mode["automatic"]], y[by_mode["automatic"]]),
                road=arrays(args.road / "development.npz", "images"),
                cifar=(pixels(raw, 12), torch.from_numpy(targets).long()))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("day-training", "night", "road", "cifar-training", "cifar-development", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--start", action="append", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    common, classes, contrast, target = exposure_pairs(args)
    ground = ground_data(args)
    val = development(args)
    calibration = torch.cat((common[0], contrast["real_night"][0], ground[0][::3]))
    results, choices, before = [], [], []
    print("Identical example counts", len(classes), len(target),
          {label: int((target == label).sum()) for label in (1, 9)}, flush=True)
    for seed, start in enumerate(args.start, 20261302):
        original = measure(read_bundle(start), val)
        before.append(dict(start=start.name, **original))
        for mode, treatments in contrast.items():
            data = torch.cat((common, treatments, treatments), dim=1)
            labels = torch.cat((classes, target, target))
            rows, choice = train(start, seed, mode, (data, labels, ground), val, calibration,
                                 original, args.epochs, args.out)
            results.extend(rows)
            choices.append(choice)
    write(args.out / "before.csv", before)
    write(args.out / "training_development.csv", results)
    write(args.out / "training_choices.csv", choices)


if __name__ == "__main__":
    main()
