"""Prepare PYNQ RAM images and compare the resident firmware's RTL output."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from eval_cifar_flip import CLASSES, image_batches


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    firmware = args.firmware.read_bytes().ljust(48 * 1024, bytes(1))
    for bank, first, last in (("lo", 0, 32 * 1024), ("hi", 32 * 1024, 48 * 1024)):
        words = (f"{int.from_bytes(firmware[i:i + 4], 'little'):08x}\n" for i in range(first, last, 4))
        (args.out / f"firmware_{bank}.mem").write_text("".join(words), encoding="ascii")
    with (args.out / "pixels.raw").open("wb") as raw, (args.out / "labels.txt").open("w", encoding="ascii") as label_file:
        for batch, labels in image_batches(args.images, None, args.size):
            raw.write(batch.tobytes())
            label_file.writelines(f"{label}\n" for label in labels)


def compare(args):
    old = np.loadtxt(args.before, delimiter=",", dtype=np.int32, ndmin=2)
    new = np.loadtxt(args.after, delimiter=",", dtype=np.int32, ndmin=2)
    labels = np.loadtxt(args.labels, dtype=np.int32, ndmin=1)
    if len(old) != len(labels) or old.shape != new.shape:
        raise ValueError("Every photo must return one complete result in both runs")
    np.testing.assert_array_equal(old[:, 0], np.arange(len(labels)))
    np.testing.assert_array_equal(old[:, :3], new[:, :3])
    np.testing.assert_array_equal(old[:, [3, 5]], new[:, [3, 5]])
    np.testing.assert_array_equal(old[:, 7:], new[:, 7:])
    if args.earlier_board:
        with args.earlier_board.open(newline="", encoding="utf-8-sig") as file:
            records = list(csv.DictReader(file))
        board_scores = [[int(row[f"final_{name}"]) for name in CLASSES] for row in records]
        np.testing.assert_array_equal(old[:, 7:], board_scores)
        np.testing.assert_array_equal(old[:, 4], [int(row["conv2_cycles"]) for row in records])
        np.testing.assert_array_equal(old[:, 6], [int(row["image_cycles"]) for row in records])
    layer_saved = old[:, 4] - new[:, 4]
    image_saved = old[:, 6] - new[:, 6]
    np.testing.assert_array_equal(image_saved, layer_saved * old[:, 1])
    result = dict(images=len(labels), correct=int((old[:, 7:].argmax(axis=1) == labels).sum()),
                  mirrored=int((old[:, 1] == 2).sum()), old_conv2=int(old[0, 4]), new_conv2=int(new[0, 4]),
                  old_cycles=float(old[:, 6].mean()), new_cycles=float(new[:, 6].mean()),
                  mean_saved=float(image_saved.mean()), minimum_saved=int(image_saved.min()),
                  maximum_saved=int(image_saved.max()))
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    for name in ("firmware", "images", "out"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--size", type=int, choices=(10, 12), required=True)
    check = modes.add_parser("compare")
    for name in ("before", "after", "labels", "out"):
        check.add_argument("--" + name, type=Path, required=True)
    check.add_argument("--earlier-board", type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else compare)(args)


if __name__ == "__main__":
    main()
