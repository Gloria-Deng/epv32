"""Check that classifier input reuse preserves all official image outputs."""

import argparse
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"image_pet_amendment_20261205"))
from compare_board import from_archive, read, write


TIMES = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_cycles", "mirror_cycles", "image_cycles")
IGNORE = {*TIMES, "request_ms", "axi_upload_ms", "arm_wait_ms", "axi_read_ms", "image_id", "index"}


def percentile95(values):
    return sorted(values)[(95*len(values)+99)//100-1]


def check(old, new, name):
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        for key in a.keys()-IGNORE:
            if a[key] != b[key]:
                raise ValueError(f"{name}, image {i}: {key} differs")
        for key in ("conv1_cycles", "conv2_cycles"):
            if a[key] != b[key]:
                raise ValueError(f"{name}, image {i}: {key} differs")
    result = dict(profile=name, images=len(old), correct=sum(
        row["label"] == row["final_prediction"] for row in new),
        replay=sum(int(row["flipped"]) for row in new))
    for key in TIMES:
        a, b = [int(row[key]) for row in old], [int(row[key]) for row in new]
        result[key+"_old_mean"] = round(mean(a), 4)
        result[key+"_new_mean"] = round(mean(b), 4)
        result[key+"_saved_mean"] = round(mean(a)-mean(b), 4)
        result[key+"_old_p95"], result[key+"_new_p95"] = percentile95(a), percentile95(b)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    work = args.work
    previous12 = from_archive("image_cat_row_20261205", "board_vehicle_learned.csv")
    previous12 += from_archive("image_pet_rows_20261205", "board_cat_only.csv")
    previous12 += from_archive("image_pet_amendment_20261205", "board_new_cat_only.csv")
    previous12 += read(work/"fresh_base.csv")
    comparisons = [
        ("10x10 CIFAR-10 balanced", read(work/"fc10_original.csv"), read(work/"fc10_reuse.csv")),
        ("12x12 all single pass", previous12, read(work/"fc12_reuse.csv")),
    ]
    result = [check(first, updated, name) for name, first, updated in comparisons]
    write(args.out/"classifier_timing.csv", result)
    for row in result:
        print(row["profile"], row["images"], row["correct"], "pool + FC saved", row["pool_fc_cycles_saved_mean"],
              "total saved", row["image_cycles_saved_mean"], flush=True)


if __name__ == "__main__":
    main()
