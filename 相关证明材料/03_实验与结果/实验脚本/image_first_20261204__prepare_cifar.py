"""Prepare real CIFAR-10 images and independent integer outputs for the RTL comparison."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from eval_cifar_board import int8_parameters, load_head, load_model, reference_scores
from eval_cifar_flip import image_batches


def words(data):
    return "\n".join(f"{value:08x}" for value in np.frombuffer(data, dtype="<u4")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "03_实验与结果/results/bench/cifar10x10_20261204"
    parameters = int8_parameters(load_model(str(model_dir / "cifar_int8.h"), str(ROOT)).graph)
    head = load_head(model_dir / "cifar_quadrants.npz")
    correct = mirrored = total = 0
    with (args.output / "images.mem").open("w", encoding="ascii", newline="\n") as images, (
        args.output / "scores.mem"
    ).open("w", encoding="ascii", newline="\n") as expected:
        for pixels, labels in image_batches(args.dataset, args.limit, 10):
            first = reference_scores(pixels, parameters, head)
            highest = np.sort(first.astype(np.int16), axis=1)
            gap = highest[:, -1] - highest[:, -2]
            mirror = gap <= 8
            final = first.astype(np.int16)
            final[mirror] += reference_scores(pixels[mirror, :, ::-1], parameters, head)
            correct += np.count_nonzero(final.argmax(axis=1) == labels)
            mirrored += np.count_nonzero(mirror)
            total += len(labels)
            for pixel, score, margin, second, result in zip(pixels, first, gap, mirror, final, strict=True):
                images.write(words(pixel.tobytes()))
                expected.write(words(score.astype("i1").tobytes() + b"\0\0"))
                expected.write(f"{(int(margin) << 8) | (1 + int(second)):08x}\n")
                expected.write(words(result.astype("<i2").tobytes()))
    print(f"{correct}/{total} correct, {mirrored} mirrored")


if __name__ == "__main__":
    main()
