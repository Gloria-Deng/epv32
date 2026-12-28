"""Compare the selected and paired image replays with both released configurations."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "image_conv2_20261205"
sys.path.insert(0, str(PREVIOUS))
from summarize_board import CLASSES, SCORES, read, write


VERSIONS = ("default", "previous", "selected", "matched")
COMMON = ("label", "margin", "flipped", "inference_count", "original_prediction", *SCORES[:10])


def load_previous(last, captures):
    with ZipFile(last) as file:
        old = {name: list(csv.DictReader(file.read(member).decode().splitlines()))
               for name, member in (("default", "kernel.csv"), ("previous", "mixed.csv"))}
    for name in VERSIONS:
        measured = read(captures / f"board_{name}.csv")
        if name in old:
            old[name].extend(measured)
        else:
            old[name] = measured
    for sample in zip(*(old[name] for name in VERSIONS), strict=True):
        for column in COMMON:
            if len({row[column] for row in sample}) != 1:
                raise ValueError(f"Image {sample[2]['index']} does not share first pass and replay in {column}")
    return old


def outcomes(records):
    correct, result = {}, {}
    for name in VERSIONS:
        rows = records[name]
        correct[name] = [row["label"] == row["final_prediction"] for row in rows]
        result[f"{name}_correct"] = sum(correct[name])
        result[f"{name}_mean_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
        result[f"{name}_conv2_cycles"] = round(mean(int(row["conv2_cycles"]) for row in rows), 4)
    for name in ("selected", "matched"):
        for baseline in ("default", "previous"):
            changes = list(zip(correct[baseline], correct[name], strict=True))
            result[f"{name}_corrected_vs_{baseline}"] = changes.count((False, True))
            result[f"{name}_regressed_vs_{baseline}"] = changes.count((True, False))
    return result


def summarize(records, start, end, source):
    subset = {name: rows[start:end] for name, rows in records.items()}
    overall = dict(source=source, images=end-start, replays=sum(int(row["flipped"]) for row in subset["default"]),
                   **outcomes(subset))
    classes = []
    for label, category in enumerate(CLASSES):
        members = {name: [row for row in rows if row["label"] == str(label)] for name, rows in subset.items()}
        if not members["default"]:
            continue
        summary = dict(source=source, label=category, images=len(members["default"]), **outcomes(members))
        for name, rows in members.items():
            values = [int(row["final_prediction"]) for row in rows]
            summary.update({f"{name}_predicted_{target}": values.count(i) for i, target in enumerate(CLASSES)})
        classes.append(summary)
    return overall, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--last-board", type=Path, default=PREVIOUS / "board_per_image.zip")
    parser.add_argument("--source-ranges", type=Path, default=PREVIOUS / "test_source_ranges.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    all_rows = load_previous(args.last_board, args.captures)
    sources = [(row["source"], int(row["first_index"]), int(row["end_index_exclusive"]))
               for row in read(args.source_ranges)]
    sources.append(("Open Images", sources[-1][-1], len(all_rows["selected"])))
    overall, classes = [], []
    for source, start, end in sources:
        summary, details = summarize(all_rows, start, end, source)
        overall.append(summary)
        classes.extend(details)
    write(args.out / "board_by_source.csv", overall)
    write(args.out / "board_by_class.csv", classes)
    for row in overall:
        print(row["source"], row["images"], *(row[f"{name}_correct"] for name in VERSIONS), flush=True)


if __name__ == "__main__":
    main()
