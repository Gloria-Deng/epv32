"""Choose camera framing on development flights before opening any held flight scores."""

import argparse
from pathlib import Path
import sys

import numpy as np

from prepare_aerial import CONFIDENCES, VIEWS, read, write


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from eval_cifar_flip import array_batches, image_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata = read(args.data / "photos.csv")
    size, infer = image_reference(args.model, verify=True)
    modes = [("current", 0., "current"), ("marked", 0., "marked")]
    modes += [(method, threshold, f"{method}_{int(threshold * 100)}")
              for method in VIEWS for threshold in CONFIDENCES]
    rows = []
    with np.load(args.data / "inputs.npz") as data:
        labels = data["labels"]
        for scale, threshold, key in modes:
            predictions = np.concatenate([infer(batch).argmax(1) for batch, _ in
                                          array_batches(data[key], labels, None, size)])
            correct = predictions == labels
            cars = labels == 1
            trucks = labels == 9
            found = "" if key == "marked" else sum(int(row[f"{key}_center_correct"]) for row in metadata)
            metric = float((correct[cars].mean() + correct[trucks].mean()) / 2)
            rows.append(dict(scale=scale, threshold=threshold, mode=key, photos=len(labels),
                             correct=int(correct.sum()), car_n=int(cars.sum()), car=int(correct[cars].sum()),
                             truck_n=int(trucks.sum()), truck=int(correct[trucks].sum()),
                             center_correct=found, balanced_accuracy=metric))
    options = [row for row in rows if row["scale"] in VIEWS]
    selected = max(options, key=lambda row: (row["balanced_accuracy"], row["center_correct"], row["threshold"]))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "crop_development.csv", rows)
    write(args.out / "crop_selected.csv", [selected])
    print("Current", rows[0], "Selected", selected, flush=True)


if __name__ == "__main__":
    main()
