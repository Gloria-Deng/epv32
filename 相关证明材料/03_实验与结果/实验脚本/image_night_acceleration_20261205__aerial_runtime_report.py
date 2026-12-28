"""Compare board outputs and paired elapsed times for the fixed-size GPU path."""

from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
import json
from pathlib import Path
import sys

import numpy as np


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_aerial_vehicle_20261205"))
from prepare_aerial import write


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SCORES = [f"final_{kind}" for kind in CLASSES]
KEYS = ("source", "group", "photo", "track", "target", "label")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(DictReader(source))


def paired_results(folder):
    order, measured = (read(folder / name) for name in ("order.csv", "board.csv"))
    pairs = defaultdict(dict)
    result = []
    with np.load(folder / "inputs.npz") as data:
        pixels = data["images"]
        for i, (row, actual) in enumerate(zip(order, measured, strict=True)):
            if int(actual["index"]) != i or row["label"] != actual["label"]:
                raise ValueError(f"Mismatched input at board row {i}")
            key = tuple(row[k] for k in KEYS)
            pairs[key][row["mode"]] = (row, actual, i)
        for key, pair in pairs.items():
            before, a, x = pair["cpu"]
            after, b, y = pair["directml"]
            matches = {name: a[name] == b[name] for name in ("final_prediction", "conv2_cycles", "image_cycles")}
            output = dict(zip(KEYS, key, strict=True))
            output.update(rgb_equal=int(np.array_equal(pixels[x], pixels[y])),
                          scores_equal=int(all(a[k] == b[k] for k in SCORES)),
                          category_equal=int(matches["final_prediction"]),
                          conv2_cycles_equal=int(matches["conv2_cycles"]),
                          total_cycles_equal=int(matches["image_cycles"]),
                          original_prediction=a["final_prediction"], gpu_prediction=b["final_prediction"],
                          cpu_cycles=int(a["image_cycles"]), gpu_cycles=int(b["image_cycles"]),
                          center_cpu=int(before["center"]), center_gpu=int(after["center"]),
                          located_correct_cpu=int(before["center"] == "1" and a["label"] == a["final_prediction"]),
                          located_correct_gpu=int(after["center"] == "1" and b["label"] == b["final_prediction"]),
                          max_box_change=max(abs(float(before[k]) - float(after[k]))
                                             for k in ("cx", "cy", "width", "height")))
            result.append(output)
    return result


def summarize_board(records):
    summary = []
    for source in ("all", *sorted({r["source"] for r in records})):
        rows = [row for row in records if source == "all" or row["source"] == source]
        counts = {k: sum(r[k] for r in rows) for k in (
            "rgb_equal", "scores_equal", "category_equal", "conv2_cycles_equal", "total_cycles_equal",
            "center_cpu", "center_gpu", "located_correct_cpu", "located_correct_gpu")}
        summary.append(dict(source=source, comparisons=len(rows), **counts,
                            cpu_cycles_mean=round(np.mean([r["cpu_cycles"] for r in rows]), 4),
                            gpu_cycles_mean=round(np.mean([r["gpu_cycles"] for r in rows]), 4),
                            max_box_change=max(r["max_box_change"] for r in rows)))
    return summary


def summarize_times(table, names):
    summary = []
    for mode in sorted({r["mode"] for r in table}):
        rows = [r for r in table if r["mode"] == mode]
        data = dict(mode=mode, count=len(rows))
        for name in names:
            elapsed = [float(r[name]) for r in rows]
            data[f"{name}_median"] = round(np.median(elapsed), 3)
            data[f"{name}_p95"] = round(np.percentile(elapsed, 95), 3)
        summary.append(data)
    return summary


def raw_times(folder):
    table = []
    expected = None
    for mode, file in (("cpu", "raw_0_cpu.txt"), ("directml", "raw_1_directml.txt"),
                       ("directml", "raw_2_directml.txt"), ("cpu", "raw_3_cpu.txt")):
        with (folder / file).open(encoding="utf-8-sig") as capture:
            actual = [json.loads(line) for line in capture if line.startswith("{")]
        names = [row["input"] for row in actual]
        if expected is None:
            expected = names
        if names != expected:
            raise ValueError(f"Image order or length changed in {file}")
        for i, row in enumerate(actual):
            table.append(dict(mode=mode, iteration=file[4], photo=row["input"], first=i == 0,
                              elapsed_ms=row["elapsed_ms"], cycles=row["cycles"], prediction=row["label"],
                              scores=" ".join(map(str, row["scores"]))))
    return table


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = paired_results(args.paired)
    write(args.out / "per_vehicle.csv", table)
    write(args.out / "board_summary.csv", summarize_board(table))
    stages = summarize_times(read(args.paired / "stages.csv"),
                             ("decode_ms", "inference_ms", "locator_ms", "crop_ms", "prepare_total_ms"))
    write(args.out / "prepare_timing.csv", stages)
    if args.raw:
        capture = raw_times(args.raw)
        write(args.out / "raw_timing.csv", capture)
        write(args.out / "raw_summary.csv",
              summarize_times([r for r in capture if not r["first"]], ("elapsed_ms",)))


if __name__ == "__main__":
    main()
