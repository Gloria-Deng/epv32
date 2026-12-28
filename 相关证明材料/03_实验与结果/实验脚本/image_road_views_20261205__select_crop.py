"""Set crop parameters on the older KITTI photos before evaluating new sources."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
from diagnose_cifar_transfer import table
from train_cifar_multiview import int8_scores, read_bundle
from train_cifar_transfer import pixels as inputs
from road_crop import detail_map, fixed_square, pixels, select_square


MODES = tuple((scales, bias, lift) for scales in ((.58, .72), (.67, .80))
              for bias in (.08, .22) for lift in (.015, .055))


def evaluation(images, labels, models, metadata):
    reduced = inputs(images.transpose(0, 3, 1, 2), 12)
    record = dict(metadata, photos=len(labels))
    for name, (parameters, head) in models.items():
        hits = int8_scores(reduced, parameters, head).argmax(1) == labels
        record.update({f"{name}_car": int(hits[labels == 1].sum()), f"{name}_truck": int(hits[labels == 9].sum())})
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.kitti) as data:
        images, labels = data["images"], data["labels"]
    pictures = [Image.fromarray(image) for image in images]
    detail = [detail_map(image) for image in pictures]
    models = {name: read_bundle(ROOT/"results"/"bench"/path) for name, path in
              (("outdoor", "image_context_20261205/outdoor_weights"),
               ("retained", "image_vehicle_margin_20261205/weights/retain_ordinary"))}
    with threadpool_limits(limits=4):
        anchor = evaluation(images, labels, models, dict(mode="ordinary", scales="1", bias=0, lift=0))
        controls = []
        for extent in (.58, .67, .72, .80):
            cropped = np.stack([pixels(image, fixed_square(image, extent)) for image in pictures])
            controls.append(evaluation(cropped, labels, models, dict(mode="center", scales=f"{extent:g}", bias=0, lift=0)))
        details = []
        for extents, bias, lift in MODES:
            cropped = np.stack([pixels(image, select_square(image, extents, bias, lift, energy))
                                for image, energy in zip(pictures, detail, strict=True)])
            details.append(evaluation(cropped, labels, models,
                                      dict(mode="detail", scales="/".join(f"{x:g}" for x in extents), bias=bias, lift=lift)))
    groups = {label: int((labels == index).sum()) for label, index in (("car", 1), ("truck", 9))}
    for record in [anchor, *controls, *details]:
        changes = [(record[f"{name}_{label}"]-anchor[f"{name}_{label}"])/count
                   for name in models for label, count in groups.items()]
        record["selection_score"] = min(changes)+float(np.mean(changes))
    fixed = max(controls, key=lambda row: row["selection_score"])
    selected = max(details, key=lambda row: row["selection_score"])
    table(args.out/"selection.csv", [dict(center=fixed["scales"], **selected)])
    table(args.out/"development.csv", [anchor, *controls, *details])
    print("Fixed crop", fixed, "detail crop", selected, flush=True)


if __name__ == "__main__":
    main()
