"""Compare the fixed models, one-row fits, and one-bias control on board outputs."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ADAPTED = BENCH / "image_cifar102_adaptation_20261205"
FIXED = BENCH / "image_conv2_20261205"
RESOLUTION = BENCH / "image_resolution_20261205"
TRANSFER = BENCH / "image_robustness_20261205"
sys.path.insert(0, str(FIXED))
from summarize_board import CLASSES, read, write


PAIRS = (("vehicle", "vehicle_learned"), ("mixed", "mixed_learned"))
LOCKED = tuple(f"{stage}_{name}" for stage in ("original", "final") for name in CLASSES if name != "cat")
MATCHED = ("label", "index", "inference_count", "conv1_cycles", "conv2_cycles", "pool_fc_cycles",
           *LOCKED)
FRESH_RANGES = (("CINIC-10 validation ImageNet", 23645, 24925), ("Oxford-IIIT Pet", 24925, 25525))


def old(path, *members):
    with ZipFile(path / "board_per_image.zip") as archive:
        return [list(csv.DictReader(archive.read(name).decode().splitlines())) for name in members]


def assert_frozen(parent, updated, start, indexed=True):
    columns = MATCHED if indexed else tuple(name for name in MATCHED if name != "index")
    for i, (a, b) in enumerate(zip(parent, updated, strict=True), start):
        for column in columns:
            if a[column] != b[column]:
                raise ValueError(f"Image {i}: frozen {column} changed from {a[column]} to {b[column]}")
        if a["final_prediction"] != b["final_prediction"] and "3" not in (a["final_prediction"], b["final_prediction"]):
            raise ValueError(f"Image {i}: prediction changed without involving cat")


def from_releases():
    default, = old(FIXED, "kernel.csv")
    open_test, recent = old(TRANSFER, "default_open_images.csv", "selected_all.csv")
    open_valid, recent_valid, mixed = old(RESOLUTION, "board_default.csv", "board_recent.csv", "board_mixed12.csv")
    cinic_default, cinic_recent, cinic_mixed, vehicle = old(
        ADAPTED, "board_default.csv", "board_recent.csv", "board_prior.csv", "board_vehicle_selected.csv")
    return {"default": default + open_test + open_valid + cinic_default,
            "recent": recent + recent_valid + cinic_recent,
            "mixed": mixed + cinic_mixed, "vehicle": vehicle}


def load(work):
    parent = {name: rows + read(work/f"board_{name}.csv") for name, rows in from_releases().items()}
    learned = {name: read(work/f"board_{name}.csv") for _, name in PAIRS}
    for before, after in PAIRS:
        # Earlier archives start numbering again when a source was submitted separately.
        assert_frozen(parent[before], learned[after], 0, indexed=False)
    rows = parent | learned
    for sample in zip(*rows.values(), strict=True):
        if len({row["label"] for row in sample}) != 1:
            raise ValueError("The board data sources differ")
    return rows


def correct(rows):
    return [row["label"] == row["final_prediction"] for row in rows]


def measure(group, comparisons):
    result = {}
    for name, rows in group.items():
        result[f"{name}_correct"] = sum(correct(rows))
        result[f"{name}_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
    for before, after in comparisons:
        transitions = list(zip(correct(group[before]), correct(group[after]), strict=True))
        result[f"{before}_to_{after}_corrected"] = transitions.count((False, True))
        result[f"{before}_to_{after}_regressed"] = transitions.count((True, False))
    return result


def summarize(source, group, comparisons):
    overview = dict(source=source, images=len(next(iter(group.values()))), **measure(group, comparisons))
    by_class = []
    for label, name in enumerate(CLASSES):
        selection = {key: [row for row in rows if row["label"] == str(label)] for key, rows in group.items()}
        count = len(next(iter(selection.values())))
        if not count:
            continue
        result = dict(source=source, label=name, images=count, **measure(selection, comparisons))
        for key, rows in selection.items():
            values = [int(row["final_prediction"]) for row in rows]
            result.update({f"{key}_predicted_{target}": values.count(i) for i, target in enumerate(CLASSES)})
        by_class.append(result)
    return overview, by_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    rows = load(args.work)
    ranges = [(row["source"], int(row["first_index"]), int(row["end_index_exclusive"]))
              for row in read(FIXED / "test_source_ranges.csv")]
    ranges.extend((("Open Images test", 21469, 21981), ("Open Images validation", 21981, 22365),
                   ("CINIC-10 test ImageNet", 22365, 23645), *FRESH_RANGES))
    overall, classes = [], []
    for name, a, b in ranges:
        group = {key: values[a:b] for key, values in rows.items()}
        source, details = summarize(name, group, PAIRS)
        overall.append(source)
        classes.extend(details)
    write(args.out/"board_by_source.csv", overall)
    write(args.out/"board_by_class.csv", classes)
    bias = read(args.work/"board_vehicle_bias.csv")
    control_ranges = (("CIFAR-10.2", 12000, 14000), *FRESH_RANGES)
    control, cursor = [], 0
    for name, a, b in control_ranges:
        end = cursor + b-a
        group = {"vehicle": rows["vehicle"][a:b], "vehicle_learned": rows["vehicle_learned"][a:b],
                 "vehicle_bias": bias[cursor:end]}
        assert_frozen(group["vehicle"], group["vehicle_bias"], a, indexed=False)
        source, details = summarize(name, group, (("vehicle", "vehicle_learned"), ("vehicle", "vehicle_bias")))
        control.append(dict(label="all", **source))
        control.extend({key: value for key, value in row.items() if "_predicted_" not in key} for row in details)
        cursor = end
    if cursor != len(bias):
        raise ValueError("Extra samples in the bias control")
    write(args.out/"bias_comparison.csv", control)
    for row in overall:
        print(row["source"], row["images"], *(row[f"{name}_correct"] for name in rows), flush=True)


if __name__ == "__main__":
    main()
