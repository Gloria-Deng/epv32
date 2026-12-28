"""Compare annotated jitter with matched locator crops at the same training budget."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_aerial_vehicle_20261205"),
               str(BENCH / "image_vehicle_selection_20261205")]
from train_aerial import arrays, ground_data, int8_scores, measure, raw_images, read_bundle, train, pixels
from prepare_aerial import read, write


def negative_positions(rows, mode):
    seen = set()
    for index, row in enumerate(rows):
        if row["mode"] != mode:
            continue
        key = (row["source"], row["photo"])
        if key not in seen:
            yield index
            seen.add(key)


def count_scene_results(rows, predicted):
    labels = np.array([int(row["label"]) for row in rows])
    centre = np.array([row["center"] == "1" for row in rows])
    supported = np.array([row.get("target_supported") == "1" for row in rows])
    allowed = np.array([row["mode"] == "requested" for row in rows])
    auto = np.array([row["mode"] == "auto" for row in rows])
    negative = np.array(list(negative_positions(rows, "requested_no_truck")), dtype=int)
    return dict(
        car=int((allowed & centre & (labels == 1) & (predicted == 1)).sum()),
        truck=int((allowed & centre & (labels == 9) & (predicted == 9)).sum()),
        confirmed_truck=int((allowed & centre & supported & (labels == 9) & (predicted == 9)).sum()),
        auto_car=int((auto & centre & (labels == 1) & (predicted == 1)).sum()),
        auto_truck=int((auto & centre & (labels == 9) & (predicted == 9)).sum()),
        false_truck=int((predicted[negative] == 9).sum()),
        false_confirmed=int((supported[negative] & (predicted[negative] == 9)).sum()),
        car_n=int((allowed & (labels == 1)).sum()),
        truck_n=int((allowed & (labels == 9)).sum()),
        negative_n=len(negative),
    )


def assess(weights, data):
    scenarios, rows, preserved = data
    score = int8_scores(scenarios, *weights).argmax(1)
    outcome = count_scene_results(rows, score)
    return dict(air=outcome["car"] + outcome["truck"], air_truck=outcome["truck"],
                **outcome, **measure(weights, preserved))


def selection(row, before):
    def change(key):
        return row[key] - before[key]

    strict = (change("truck") + change("confirmed_truck")) / max(1, row["truck_n"])
    ordinary = (change("car") + change("auto_car") + change("auto_truck")) / (row["car_n"] + row["truck_n"])
    false = (change("false_truck") + 2 * change("false_confirmed")) / max(1, row["negative_n"])
    protected = change("road") / row["road_n"] + change("cifar") / row["cifar_n"]
    return .42 * strict + .30 * ordinary - .23 * false + .05 * protected


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("common", "night-training", "examples", "road", "cifar-training", "cifar-development", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.out.mkdir(parents=True, exist_ok=True)
    common_mark, common_labels = arrays(args.common / "inputs.npz", "marked")
    common_jitter, _ = arrays(args.common / "inputs.npz", "jitter")
    night_mark, night_labels = arrays(args.night_training / "inputs.npz", "images")
    training = args.examples / "training/inputs.npz"
    marked, labels = arrays(training, "marked")
    localized, _ = arrays(training, "localized")
    jittered, _ = arrays(training, "jittered")
    ground = ground_data(args)
    all_labels = torch.cat((common_labels, night_labels, labels, labels))
    first_view = torch.cat((common_mark, night_mark, marked, marked))
    night_dimmed = (night_mark + 1) * .78 - 1
    other = {name: torch.stack((first_view, torch.cat((common_jitter, night_dimmed, view, view))))
             for name, view in (("jittered", jittered), ("localized", localized))}
    calibration = torch.cat((common_mark, marked, localized, ground[0][::3]))
    development = args.examples / "development"
    scenarios, _ = arrays(development / "inputs.npz", "images")
    cifar, cifar_labels = raw_images(args.cifar_development)
    preserved = dict(road=arrays(args.road / "development.npz", "images"),
                     cifar=(pixels(cifar, 12), torch.from_numpy(cifar_labels).long()))
    test = scenarios, read(development / "order.csv"), preserved
    before = assess(read_bundle(args.start[0]), test)
    print("Development before", before, flush=True)
    write(args.out / "before.csv", [before])
    history, choices = [], []
    for seed, start in enumerate(args.start, 20261205):
        for name, data in other.items():
            rows, choice = train(start, seed, name, (data, all_labels, ground), test, calibration,
                                 before, args.epochs, args.out, evaluate=assess, rank_candidate=selection)
            history.extend(rows)
            choices.append(choice)
    write(args.out / "development.csv", history)
    write(args.out / "choices.csv", choices)


if __name__ == "__main__":
    main()
