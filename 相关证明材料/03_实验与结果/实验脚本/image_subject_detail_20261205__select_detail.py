"""Select a vehicle view on development cameras, then stage fixed views for the board."""

import argparse
from pathlib import Path
import sys

import numpy as np

from prepare_detail_views import OPTIONS, read, write


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from eval_cifar_flip import array_batches, image_reference


CLASSIFIER = ROOT / "03_实验与结果/results/bench/image_domain_train_20261205/weights/small_ordinary"


def active_crops(detected, maximum):
    return (detected[:, 2] >= .45) & (detected[:, :2].max(1) <= maximum)


def detect(rows):
    return np.array([[float(row[k]) for k in ("detected_width", "detected_height", "detector_confidence")]
                     for row in rows])


def scores(head, size, pixels, labels):
    return np.concatenate([head(tensor) for tensor, _ in array_batches(pixels, labels, None, size)])


def fit(args):
    rows = read(args.data / "photos.csv")
    size, head = image_reference(CLASSIFIER, verify=True)
    with np.load(args.data / "views.npz") as source:
        labels = source["labels"]
        formats = {mode: scores(head, size, source[mode], labels)
                   for mode in ("context", "tight", *OPTIONS)}
    detected = detect(rows)
    cameras = np.asarray([row["source"] == "AAU" for row in rows])
    reports = []
    original = formats["context"].argmax(1) == labels
    for mode, output in formats.items():
        gates = (1.,) if mode == "context" else (.22, .35, .55, 1.)
        for maximum in gates:
            new = active_crops(detected, maximum)
            predicted = np.where(new, output.argmax(1), formats["context"].argmax(1))
            correct = predicted == labels
            report = dict(mode=mode, max_side=maximum, uses_detail=int(new.sum()) if mode != "context" else 0)
            for name, take in (("aau", cameras), ("bdd", ~cameras)):
                report[name] = int(correct[take].sum())
                for group, label in (("car", 1), ("truck", 9)):
                    report[f"{name}_{group}"] = int(correct[take & (labels == label)].sum())
            aau_gain = report["aau"] - original[cameras].sum()
            bdd_gain = report["bdd"] - original[~cameras].sum()
            report["rank"] = float(aau_gain / cameras.sum() + .35 * bdd_gain / (~cameras).sum())
            reports.append(report)
    original = reports[0]
    candidates = [row for row in reports[1:] if row["bdd"] >= original["bdd"] - 2
                  and row["bdd_car"] >= original["bdd_car"] - 4
                  and row["bdd_truck"] >= original["bdd_truck"] - 4]
    selected = max(candidates or reports[1:], key=lambda row: (row["rank"], -row["uses_detail"]))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "development.csv", reports)
    write(args.out / "selected.csv", [selected])
    print("Context", original, "selected", selected, flush=True)


def stage(args):
    policy = read(args.policy)[0]
    manifest, collection = [], []
    for dataset in args.data:
        rows = read(dataset / "photos.csv")
        use = active_crops(detect(rows), float(policy["max_side"]))
        with np.load(dataset / "views.npz") as file:
            labels = file["labels"]
            ordinary = file["context"]
            candidate = ordinary.copy()
            candidate[use] = file[policy["mode"]][use]
            views = {"context": ordinary, "selected": candidate}
            for mode in ("marked_native", "marked_six_pixels"):
                if mode in file:
                    views[mode] = file[mode]
            for mode, pixels in views.items():
                manifest.extend(dict(**row, view=mode, used_selected=int(used and mode == "selected"))
                                for row, used in zip(rows, use, strict=True))
                collection.append(pixels)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(collection),
                        labels=[int(row["label"]) for row in manifest])
    write(args.out / "photo_order.csv", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    development = commands.add_parser("fit")
    development.add_argument("--data", type=Path, required=True)
    output = commands.add_parser("stage")
    output.add_argument("--data", type=Path, nargs="+", required=True)
    output.add_argument("--policy", type=Path, required=True)
    for subcommand in (development, output):
        subcommand.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.command == "fit" else stage)(args)


if __name__ == "__main__":
    main()
