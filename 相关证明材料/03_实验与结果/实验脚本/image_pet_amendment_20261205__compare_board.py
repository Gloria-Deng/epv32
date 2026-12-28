"""Summarize the complete, held-out and conditional EPV32 comparisons."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH/"image_pet_rows_20261205"))
from summarize import CLASSES, RANGES, read, write


PET_NAMES = ("cat", "dog")
CANDIDATE_NAMES = ("frog", "horse")
SCORE_COLUMNS = ("original", "final")


def from_archive(folder, member):
    with ZipFile(BENCH/folder/"board_per_image.zip") as archive:
        return list(csv.DictReader(archive.read(member).decode().splitlines()))


def derive(base, contender):
    counts = dict(corrected=0, regressed=0, changed=0, invoked=0)
    added = []
    skip = []
    for a, b in zip(base, contender, strict=True):
        if any(a[name] != b[name] for name in ("label", "conv1_cycles", "conv2_cycles", "inference_count")):
            raise ValueError(f"Image {b['index']} differs before the classifier")
        previous = int(a["final_prediction"])
        updated = int(b["final_prediction"])
        label = int(a["label"])
        if any(a[f"{prefix}_{cls}"] != b[f"{prefix}_{cls}"]
               for prefix in SCORE_COLUMNS for cls in CLASSES if cls not in PET_NAMES):
            raise ValueError(f"Image {b['index']} changed a score outside cat/dog")
        delta = int(b["image_cycles"])-int(a["image_cycles"])
        best = int(a["final_"+CLASSES[previous]])
        best_pet = max(int(a["final_cat"]), int(a["final_dog"]))
        eligible = CLASSES[previous] in CANDIDATE_NAMES and best-best_pet <= 4
        (added if eligible else skip).append(delta)
        if previous != updated:
            if not eligible or CLASSES[updated] not in PET_NAMES:
                raise ValueError(f"Image {b['index']} changed a protected prediction")
            counts["changed"] += 1
            counts["corrected"] += updated == label
            counts["regressed"] += previous == label
    counts["invoked"] = len(added)
    counts["invoked_added_cycles"] = round(mean(added), 4) if added else 0
    counts["other_added_cycles"] = round(mean(skip), 4) if skip else 0
    return counts


def metrics(models):
    result = {}
    for name, rows in models.items():
        cycles = sorted(int(row["image_cycles"]) for row in rows)
        n = len(cycles)
        result[f"{name}_correct"] = sum(row["label"] == row["final_prediction"] for row in rows)
        result[f"{name}_average_cycles"] = round(mean(cycles), 4)
        result[f"{name}_p95_cycles"] = cycles[(95*n+99)//100-1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    work = args.work
    original = from_archive("image_cat_row_20261205", "board_vehicle_learned.csv")
    original += from_archive("image_pet_rows_20261205", "board_cat_only.csv")
    original += read(work/"board_new_cat_only.csv")
    joint = from_archive("image_pet_rows_20261205", "board_joint.csv") + read(work/"board_new_joint.csv")
    initial = read(work/"board_amendment.csv")
    fast = read(work/"board_fast.csv")
    for a, b in zip(initial, fast, strict=True):
        skip = {"first_cycles", "image_cycles", "request_ms", "axi_upload_ms", "arm_wait_ms", "axi_read_ms",
                "pool_fc_cycles"}
        if any(a[key] != b[key] for key in a if key not in skip):
            raise ValueError(f"The faster check changed image {a['index']}")
    models = dict(original=original, joint=joint, amendment=initial, fast=fast)
    length = len(original)
    groups = (*RANGES, ("CIFARNet holdout", RANGES[-1][2], length), ("All images", 0, length))
    by_source, per_class = [], []
    for source, start, end in groups:
        data = {model: rows[start:end] for model, rows in models.items()}
        by_source.append(dict(source=source, images=end-start, **metrics(data), **derive(data["original"], data["fast"])))
        for label, cls in enumerate(CLASSES):
            indices = [i for i, row in enumerate(data["original"]) if int(row["label"]) == label]
            if indices:
                rows = {model: [values[i] for i in indices] for model, values in data.items()}
                per_class.append(dict(source=source, label=cls, images=len(indices), **metrics(rows),
                                      **derive(rows["original"], rows["fast"])))
    write(args.out/"board_by_source.csv", by_source)
    write(args.out/"board_by_class.csv", per_class)


if __name__ == "__main__":
    main()
