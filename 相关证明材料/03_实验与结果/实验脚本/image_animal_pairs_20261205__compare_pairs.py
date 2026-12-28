"""Combine the matched PYNQ-Z2 runs by source, class and corrected pair."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH/"image_pet_amendment_20261205"))
from compare_board import CLASSES, RANGES, from_archive, metrics, read, write


def compare(original, updated, pair_specs):
    count = Counter()
    changes = Counter()
    called, skipped = [], []
    for index, (old, new) in enumerate(zip(original, updated, strict=True)):
        for key in ("label", "conv1_cycles", "conv2_cycles", "margin", "inference_count"):
            if old[key] != new[key]:
                raise ValueError(f"Image {index}: unexpected {key} change")
        before = [int(old["final_"+label]) for label in CLASSES]
        after = [int(new["final_"+label]) for label in CLASSES]
        first, second = sorted(range(len(before)), key=lambda cls: (-before[cls], cls))[:2]
        pair = tuple(sorted((first, second)))
        gap = before[first]-before[second]
        eligible = 0 < gap <= pair_specs.get(pair, 0)
        delta = int(new["image_cycles"])-int(old["image_cycles"])
        (called if eligible else skipped).append(delta)
        if before == after:
            continue
        reordered = before.copy()
        reordered[first], reordered[second] = reordered[second], reordered[first]
        if not eligible or after != reordered or int(new["final_prediction"]) != second:
            raise ValueError(f"Image {index}: unexpected scores after pairwise refinement")
        actual = int(old["label"])
        count["changed"] += 1
        count["corrected"] += actual == second
        count["regressed"] += actual == first
        changes[CLASSES[actual], CLASSES[first], CLASSES[second]] += 1
    return dict(invoked=len(called), changed=count["changed"], corrected=count["corrected"],
                regressed=count["regressed"], invoked_added_cycles=round(mean(called), 4) if called else 0,
                skipped_added_cycles=round(mean(skipped), 4) if skipped else 0), changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    work = args.work
    original = from_archive("image_cat_row_20261205", "board_vehicle_learned.csv")
    original += from_archive("image_pet_rows_20261205", "board_cat_only.csv")
    original += from_archive("image_pet_amendment_20261205", "board_new_cat_only.csv")
    length = len(original)
    original += read(work/"fresh_base.csv")
    joint = from_archive("image_pet_rows_20261205", "board_joint.csv")
    joint += from_archive("image_pet_amendment_20261205", "board_new_joint.csv") + read(work/"fresh_joint.csv")
    amendment = from_archive("image_pet_amendment_20261205", "board_fast.csv") + read(work/"fresh_amendment.csv")
    revised = read(work/"pair_all.csv")
    with np.load(args.out/"selected/cifar_quadrants.npz") as parameters:
        specs = {tuple(pair): int(margin) for pair, margin in zip(
            parameters["animal_pairs"], parameters["pair_margin"], strict=True)}
    sources = (*RANGES, ("CIFARNet holdout", RANGES[-1][2], length),
               ("ImageNetV2 matched-frequency", length, len(original)), ("All images", 0, len(original)))
    by_source, by_class, changes = [], [], []
    for source, start, stop in sources:
        data = dict(original=original[start:stop], joint=joint[start:stop],
                    amendment=amendment[start:stop], pair=revised[start:stop])
        comparison, changeset = compare(data["original"], data["pair"], specs)
        by_source.append(dict(source=source, images=stop-start, **metrics(data), **comparison))
        for (truth, before, new), images in sorted(changeset.items()):
            changes.append(dict(source=source, label=truth, old_prediction=before, new_prediction=new, images=images))
        for cls, label in enumerate(CLASSES):
            subset = [i for i, row in enumerate(data["original"]) if int(row["label"]) == cls]
            if subset:
                measured = {variant: [rows[i] for i in subset] for variant, rows in data.items()}
                by_class.append(dict(source=source, label=label, images=len(subset), **metrics(measured)))
    write(args.out/"board_by_source.csv", by_source)
    write(args.out/"board_by_class.csv", by_class)
    if changes:
        write(args.out/"changed_predictions.csv", changes)


if __name__ == "__main__":
    main()
