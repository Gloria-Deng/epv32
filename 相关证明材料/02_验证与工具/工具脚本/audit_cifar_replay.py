"""Trace changed truck decisions to the two integer mirror classifiers."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from pathlib import Path

import numpy as np

from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_board import int8_parameters, load_head, load_model
from eval_cifar_flip import CLASSES
from train_cifar_int8 import forward_int8, requant_int8
from tools.cifar_quadrants import quadrant_features


TRUCK = CLASSES.index("truck")
CAR = CLASSES.index("automobile")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def vector(row, stage):
    return np.array([int(row[f"{stage}_{name}"]) for name in CLASSES], dtype=np.int64)


def board_pairs(before, after):
    for old, new in zip(read_rows(before), read_rows(after), strict=True):
        shared = ("index", "label", "margin", "flipped", "original_prediction", "inference_count")
        if any(old[key] != new[key] for key in shared) or not np.array_equal(vector(old, "original"),
                                                                             vector(new, "original")):
            raise ValueError(f"Incompatible first-pass output at image {old['index']}")
        yield old, new


def breakdown(rgb, model_path):
    model = load_model(str(model_path / "cifar_int8.h"), str(model_path))
    weights, bias, multiplier, shift = load_head(model_path / "cifar_quadrants.npz")
    pix = quantized_pixels(area_pixels(rgb.transpose(0, 3, 1, 2), 10)) / 127
    _, layers = forward_int8(pix, int8_parameters(model.graph), want_layers=True)
    pooled = quadrant_features(layers["l2"], include_mean=True)
    inputs = pooled.astype(np.int64) @ weights.astype(np.int64).T + bias
    quantized = requant_int8(inputs, multiplier, shift, 0)
    scale = multiplier.astype(np.float64) / (1 << (31 + shift))
    delta = weights[TRUCK].astype(np.float64) * scale[TRUCK] - weights[CAR] * scale[CAR]
    terms = (pooled * delta).reshape(len(rgb), 8, 16).sum(axis=2)
    return quantized, terms, float(bias[TRUCK] * scale[TRUCK] - bias[CAR] * scale[CAR])


def save_sheet(images, rows, out):
    from PIL import Image, ImageDraw
    width, height = 206, 170
    canvas = Image.new("RGB", (width * 4, height * ((len(rows) + 3) // 4)), "#edf1f5")
    annotation = ImageDraw.Draw(canvas)
    for i, (image, row) in enumerate(zip(images, rows, strict=True)):
        left, top = i % 4 * width, i // 4 * height
        thumb = Image.fromarray(image).resize((128, 128), Image.Resampling.NEAREST)
        canvas.paste(thumb, (left + 10, top + 6))
        annotation.text((left + 10, top + 138), f"#{row['index']}  truck - car", fill="#162635")
        annotation.text((left + 10, top + 151),
                        f"first {row['first_gap']:+d} | old {row['old_final_gap']:+d} | other {row['new_final_gap']:+d}",
                        fill="#162635")
    canvas.save(out)


def audit(args):
    pairs = list(board_pairs(args.default, args.paired))
    selected = [(old, new) for old, new in pairs if int(old["label"]) == TRUCK
                and int(old["final_prediction"]) == TRUCK and int(new["final_prediction"]) == CAR]
    if not selected:
        raise ValueError("No truck-to-car changes in this comparison")
    indices = [int(old["index"]) for old, _ in selected]
    with np.load(args.dataset, allow_pickle=False) as dataset:
        images = dataset["images"][indices]
        labels = dataset["labels"][indices]
    if np.any(labels != TRUCK):
        raise ValueError("Image source and board labels do not agree")
    mirror = images[:, :, ::-1, :]
    old_logits, old_terms, old_bias = breakdown(mirror, args.old_weights)
    new_logits, new_terms, new_bias = breakdown(mirror, args.new_weights)
    converted = (new_logits.astype(np.int64) * args.numerator + 32768) >> 16
    rows = []
    for i, (old, new) in enumerate(selected):
        first, second, paired_second = [vector(row, stage) for row, stage in
                                       ((old, "original"), (old, "flip"), (new, "flip"))]
        if not np.array_equal(second, old_logits[i]) or not np.array_equal(paired_second, converted[i]):
            raise ValueError(f"Integer mirror scores disagree at image {old['index']}")
        both = [vector(old, "final"), vector(new, "final")]
        def gap(scores):
            return int(scores[TRUCK] - scores[CAR])
        scale = args.numerator / 65536
        bias_delta = scale * new_bias - old_bias
        terms_delta = new_terms[i] * scale - old_terms[i]
        change = gap(paired_second) - gap(second)
        row = dict(index=indices[i], first_class=CLASSES[int(old["original_prediction"])],
                   first_gap=gap(first), old_mirror_gap=gap(second), candidate_raw_gap=gap(new_logits[i]),
                   candidate_scaled_gap=gap(paired_second), old_final_gap=gap(both[0]),
                   new_final_gap=gap(both[1]), mirror_gap_change=change, head_bias_change=bias_delta,
                   rounding_change=change - bias_delta - terms_delta.sum())
        for feature, offset in (("peak", 0), ("mean", 4)):
            for quadrant, q in enumerate(("top_left", "top_right", "bottom_left", "bottom_right"), offset):
                row[f"{feature}_{q}_change"] = terms_delta[quadrant]
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "truck_to_automobile.csv").open("w", newline="", encoding="utf-8") as file:
        output = csv.DictWriter(file, rows[0].keys())
        output.writeheader()
        output.writerows(rows)
    save_sheet(images, rows, args.out / "truck_comparison.png")
    print(f"{len(rows)} changed images among {len(pairs)} decisions")
    for row in rows:
        print(row["index"], row["first_class"], row["first_gap"], row["old_mirror_gap"], row["candidate_raw_gap"],
              row["candidate_scaled_gap"], row["old_final_gap"], row["new_final_gap"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "default", "paired", "old-weights", "new-weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--numerator", type=int, required=True, help="mirror score scale numerator, denominator 65536")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
