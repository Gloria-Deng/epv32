"""Build matched board inputs and measure corrections and new errors by source."""

import argparse
from pathlib import Path
import sys

import numpy as np

from prepare_pets import write_csv


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_conv2_20261205"))
from summarize_board import accuracy, class_summary, read, timings


def stage(args):
    arrays, labels, sources = [], [], []
    offset = 0
    for item in args.inputs:
        name, path = item.split("=", 1)
        with np.load(path) as data:
            rgb = data["images"]
            if rgb.shape[1:] == (3, 32, 32):
                rgb = rgb.transpose(0, 2, 3, 1)
            label = data["labels"]
            arrays.append(rgb)
            labels.append(label)
        sources.append(dict(source=name, first_index=offset, end_index_exclusive=offset + len(label)))
        offset += len(label)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "images.npz", images=np.concatenate(arrays), labels=np.concatenate(labels))
    write_csv(args.out / "sources.csv", sources)


def compare(args):
    sources = read(args.sources)
    own, categories, examples = [], [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for pairing in args.pair:
        name, before, after = pairing.split("=", 2)
        old, new = read(Path(before)), read(Path(after))
        for x, y in zip(old, new, strict=True):
            if (x["index"] != y["index"] or x["image_id"] != y["image_id"] or x["label"] != y["label"]
                    or x["inference_count"] != "1" or y["inference_count"] != "1"):
                raise ValueError(f"Unequal input or pass count at {x['index']}")
        for source in (*sources, dict(source="all", first_index=0, end_index_exclusive=len(old))):
            portion = slice(int(source["first_index"]), int(source["end_index_exclusive"]))
            key = source["source"]
            a, b = old[portion], new[portion]
            time_before, time_after = timings(a), timings(b)
            own.append(dict(comparison=name, source=key, **accuracy(a, b),
                            before_cycles=time_before["image_cycles"], after_cycles=time_after["image_cycles"],
                            before_conv2=time_before["conv2_cycles"], after_conv2=time_after["conv2_cycles"]))
            categories.extend(dict(comparison=name, **row) for row in class_summary(key, a, b))
            if key != "all":
                for x, y in zip(a, b, strict=True):
                    if x["final_prediction"] != y["final_prediction"]:
                        examples.append(dict(comparison=name, source=key, index=x["index"], label=x["label"],
                                             before=x["final_prediction"], after=y["final_prediction"]))
    write_csv(args.out / "pet_board_sources.csv", own)
    write_csv(args.out / "pet_board_classes.csv", categories)
    if examples:
        write_csv(args.out / "pet_changed_photos.csv", examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    collect = command.add_parser("prepare")
    collect.add_argument("--inputs", nargs="+", required=True)
    report = command.add_parser("compare")
    report.add_argument("--sources", type=Path, required=True)
    report.add_argument("--pair", action="append", required=True)
    for mode in (collect, report):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (stage if args.command == "prepare" else compare)(args)


if __name__ == "__main__":
    main()
