"""Summarize the eight board datasets and the vehicle comparison."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "image_resolution_20261205"
ROBUST = HERE.parent / "image_robustness_20261205"
FIXED = HERE.parent / "image_conv2_20261205"
sys.path.insert(0, str(FIXED))
from summarize_board import CLASSES, read, write


RECORDS = ("default", "recent", "prior", "parent", "vehicle_selected", "broad")
PAIRS = (("default", "vehicle_selected"), ("parent", "vehicle_selected"), ("prior", "broad"))


def archived(path, *members):
    with ZipFile(path) as archive:
        return [list(csv.DictReader(archive.read(name).decode().splitlines())) for name in members]


def load_all(work):
    default, = archived(FIXED / "board_per_image.zip", "kernel.csv")
    open_test, recent = archived(ROBUST / "board_per_image.zip", "default_open_images.csv", "selected_all.csv")
    open_valid, recent_valid, prior, parent = archived(
        PREVIOUS / "board_per_image.zip", "board_default.csv", "board_recent.csv", "board_mixed12.csv", "board_formal12.csv")
    previous = dict(default=default+open_test+open_valid, recent=recent+recent_valid, prior=prior, parent=parent)
    records = {name: previous.get(name, [])+read(work/f"board_{name}.csv") for name in RECORDS}
    for group in zip(*records.values(), strict=True):
        if len({row["label"] for row in group}) != 1:
            raise ValueError(f"Different labels for input {group[-1]['index']}")
        if any(row["inference_count"] != "1" for row in group[2:]):
            raise ValueError(f"Expected a single inference for input {group[-1]['index']}")
    return records, len(default), len(default)+len(open_test), len(prior)


def outcomes(group, pairs):
    statistics, hits = {}, {}
    for name, rows in group.items():
        hits[name] = [row["label"] == row["final_prediction"] for row in rows]
        statistics[f"{name}_correct"] = sum(hits[name])
        statistics[f"{name}_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
    for first, second in pairs:
        changes = list(zip(hits[first], hits[second], strict=True))
        statistics[f"{first}_to_{second}_corrected"] = changes.count((False, True))
        statistics[f"{first}_to_{second}_regressed"] = changes.count((True, False))
    return statistics


def per_class(group, source):
    for label, name in enumerate(CLASSES):
        rows = {run: [item for item in items if item["label"] == str(label)] for run, items in group.items()}
        images = len(rows["default"])
        if not images:
            continue
        entry = dict(source=source, label=name, images=images, **outcomes(rows, PAIRS))
        for run, items in rows.items():
            outputs = [int(item["final_prediction"]) for item in items]
            entry.update({f"{run}_predicted_{predicted}": outputs.count(i) for i, predicted in enumerate(CLASSES)})
        yield entry


def ablations(work, records, cinic_start):
    modes = ("vehicle_control", "vehicle_unblended")
    controls = {mode: read(work/f"board_{mode}.csv") for mode in modes}
    boundaries = (("CIFAR-10.2", slice(12000, 14000), slice(0, 2000)),
                  ("CINIC-10 ImageNet", slice(cinic_start, None), slice(2000, None)))
    rows = []
    for source, original, trial in boundaries:
        main = {name: records[name][original] for name in ("parent", "vehicle_selected")}
        group = main | {name: controls[name][trial] for name in modes}
        for sample in zip(*group.values(), strict=True):
            if len({row["label"] for row in sample}) != 1:
                raise ValueError(f"Vehicle comparison order differs for {source}")
        for key, label in (("all", None), *zip(CLASSES, range(len(CLASSES)), strict=True)):
            metrics = group if label is None else {
                name: [row for row in values if row["label"] == str(label)] for name, values in group.items()}
            rows.append(dict(source=source, label=key, images=len(metrics["parent"]),
                             **outcomes(metrics, (("parent", "vehicle_selected"),))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    records, open_test, open_valid, cinic = load_all(args.work)
    sources = [(row["source"], int(row["first_index"]), int(row["end_index_exclusive"]))
               for row in read(FIXED / "test_source_ranges.csv")]
    sources.extend((("Open Images test", open_test, open_valid),
                    ("Open Images validation", open_valid, cinic),
                    ("CINIC-10 ImageNet", cinic, len(records["default"]))))
    by_source, by_class = [], []
    for name, start, end in sources:
        group = {run: rows[start:end] for run, rows in records.items()}
        by_source.append(dict(source=name, images=end-start, **outcomes(group, PAIRS)))
        by_class.extend(per_class(group, name))
    write(args.out/"board_by_source.csv", by_source)
    write(args.out/"board_by_class.csv", by_class)
    write(args.out/"vehicle_ablations.csv", ablations(args.work, records, cinic))
    for row in by_source:
        print(row["source"], row["images"], *(row[f"{name}_correct"] for name in RECORDS), flush=True)


if __name__ == "__main__":
    main()
