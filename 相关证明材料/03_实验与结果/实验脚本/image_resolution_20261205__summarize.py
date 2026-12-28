"""Summarize paired single-pass resolutions and the two published image configurations."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "image_conv2_20261205"
ROBUST = HERE.parent / "image_robustness_20261205"
sys.path.insert(0, str(PREVIOUS))
from summarize_board import CLASSES, read, write


RUNS = ("default", "recent", "formal10", "formal12", "mixed10", "mixed12")
PAIRS = (("formal10", "formal12"), ("mixed10", "mixed12"), ("default", "mixed12"), ("recent", "mixed12"))


def archived(path, *members):
    with ZipFile(path) as archive:
        return [list(csv.DictReader(archive.read(member).decode().splitlines())) for member in members]


def load(captures):
    default, = archived(PREVIOUS / "board_per_image.zip", "kernel.csv")
    initial_oi, recent = archived(ROBUST / "board_per_image.zip", "default_open_images.csv", "selected_all.csv")
    rows = {"default": default + initial_oi + read(captures/"board_default.csv"),
            "recent": recent + read(captures/"board_recent.csv")}
    for name in RUNS[2:]:
        rows[name] = read(captures/f"board_{name}.csv")
    for sample in zip(*rows.values(), strict=True):
        if len({item["label"] for item in sample}) != 1:
            raise ValueError(f"Run image order differs near image {sample[-1]['index']}")
        if any(item["inference_count"] != "1" for item in sample[2:]):
            raise ValueError("The resolution trials require one pass per image")
    return rows, (len(default), len(default) + len(initial_oi), len(rows["default"]))


def outcomes(group):
    result, correct = {}, {}
    for name in RUNS:
        rows = group[name]
        correct[name] = [row["label"] == row["final_prediction"] for row in rows]
        result[name+"_correct"] = sum(correct[name])
        result[name+"_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
        result[name+"_conv2"] = round(mean(int(row["conv2_cycles"]) for row in rows), 4)
    for before, after in PAIRS:
        paired = list(zip(correct[before], correct[after], strict=True))
        prefix = f"{before}_to_{after}"
        result[prefix+"_corrected"] = paired.count((False, True))
        result[prefix+"_regressed"] = paired.count((True, False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", required=True, type=Path)
    parser.add_argument("--out", default=HERE, type=Path)
    args = parser.parse_args()
    runs, (a, b, c) = load(args.captures)
    ranges = [(row["source"], int(row["first_index"]), int(row["end_index_exclusive"]))
              for row in read(PREVIOUS / "test_source_ranges.csv")]
    ranges.extend((("Open Images test", a, b), ("Open Images validation", b, c)))
    by_source, by_class = [], []
    for source, start, end in ranges:
        group = {name: rows[start:end] for name, rows in runs.items()}
        by_source.append(dict(source=source, images=end-start, **outcomes(group)))
        for i, label in enumerate(CLASSES):
            part = {name: [row for row in rows if row["label"] == str(i)] for name, rows in group.items()}
            if not part["default"]:
                continue
            summary = dict(source=source, label=label, images=len(part["default"]), **outcomes(part))
            for name, rows in part.items():
                predictions = [int(row["final_prediction"]) for row in rows]
                summary.update({f"{name}_predicted_{category}": predictions.count(value)
                                for value, category in enumerate(CLASSES)})
            by_class.append(summary)
    write(args.out/"board_by_source.csv", by_source)
    write(args.out/"board_by_class.csv", by_class)
    for row in by_source:
        print(row["source"], row["images"], *(row[f"{name}_correct"] for name in RUNS), flush=True)


if __name__ == "__main__":
    main()
