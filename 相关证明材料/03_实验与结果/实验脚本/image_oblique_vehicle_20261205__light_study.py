"""Choose a bounded contrast adjustment on development clips and measure real dark aerial inputs."""

import argparse
from pathlib import Path
import sys

import numpy as np


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_aerial_vehicle_20261205"), str(BENCH.parents[1] / "tools")]
from prepare_aerial import read, write
from eval_cifar_flip import array_batches, image_reference


def percentiles(images):
    luminance = images @ np.array((.2126, .7152, .0722), dtype=np.float32)
    return np.percentile(luminance, 90, axis=(1, 2))


def lift(images, upper, limit, goal):
    scale = np.ones(len(images), dtype=np.float32)
    dim = (upper < limit) & (upper >= 3)
    scale[dim] = np.clip(goal / upper[dim], 1., 3.4)
    return np.rint(images * scale[:, None, None, None]).clip(0, 255).astype(np.uint8), dim


def predict(infer, size, images, labels):
    return np.concatenate([infer(batch).argmax(1) for batch, _ in array_batches(images, labels, None, size)])


def choose(development, bundle, destination):
    with np.load(development / "inputs.npz") as data:
        images, labels = data["selected"], data["labels"]
    size, infer = image_reference(bundle, verify=True)
    shadowed = np.concatenate([np.rint(images * factor).astype(np.uint8) for factor in (.32, .48, .65)])
    shadow_labels = np.tile(labels, 3)
    plain = predict(infer, size, images, labels) == labels
    shadow = predict(infer, size, shadowed, shadow_labels) == shadow_labels
    quantiles = percentiles(images)
    dark_quantiles = percentiles(shadowed)
    rows = []
    for ceiling in (48, 66, 84):
        for target in (88, 112, 136):
            ordinary, plain_edits = lift(images, quantiles, ceiling, target)
            darker, dark_edits = lift(shadowed, dark_quantiles, ceiling, target)
            right = predict(infer, size, ordinary, labels) == labels
            dark_right = predict(infer, size, darker, shadow_labels) == shadow_labels
            paired = [float(dark_right[shadow_labels == group].mean() - shadow[shadow_labels == group].mean())
                      for group in (1, 9)]
            rows.append(dict(ceiling=ceiling, target=target, normal=len(plain), normal_before=int(plain.sum()),
                             normal_after=int(right.sum()), normal_edits=int(plain_edits.sum()),
                             dark=len(shadow), dark_before=int(shadow.sum()), dark_after=int(dark_right.sum()),
                             dark_edits=int(dark_edits.sum()),
                             selection=float(np.mean(paired) + (right.mean() - plain.mean()) * .5)))
    write(destination / "light_development.csv", rows)
    chosen = max(rows, key=lambda row: (row["selection"], row["normal_after"], -row["normal_edits"]))
    write(destination / "light_choice.csv", [chosen])
    print(chosen, flush=True)
    return chosen


def freeze(args, choice):
    pictures, targets, manifest = [], [], []
    for folder in args.holdout:
        with np.load(folder / "inputs.npz") as data:
            images, labels = data["selected"], data["labels"]
        upper = percentiles(images)
        lighter, revised = lift(images, upper, choice["ceiling"], choice["target"])
        original = read(folder / "photos.csv")
        for sample, p90, changed in zip(original, upper, revised, strict=True):
            sample["luminance_p90"] = round(p90, 3)
            sample["revised"] = int(changed)
        for mode, view in (("selected", images), ("lifted", lighter)):
            pictures.append(view)
            targets.append(labels)
            manifest.extend(dict(**row, view=mode) for row in original)
    write(args.out / "order.csv", manifest)
    np.savez_compressed(args.out / "inputs.npz", labels=np.concatenate(targets), images=np.concatenate(pictures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze(args, choose(args.development, args.model, args.out))


if __name__ == "__main__":
    main()
