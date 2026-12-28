#!/usr/bin/env python3
"""Show located, not-located and ordinary outputs on real photos with the shared decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from eval_cifar_board import image_features
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ordinary", type=Path, default=ROOT / "demo/pynq_z2/deer_test26.png")
    parser.add_argument("--out", type=Path, default=HERE / "examples.json")
    args = parser.parse_args()
    locator = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
    classifier = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
    _, reference = image_reference(classifier, True)
    preparation = RoadPreparation("aerial", locator_model=locator)
    cases = [
        ("car_valid_box", args.data_root / "uavdt_images/M0205_000362.jpg", True),
        ("dark_no_box", args.data_root / "dronevehicle_night/empty_candidates/test/05942.jpg", True),
        ("ordinary_image", args.ordinary, False),
    ]
    results = []
    for name, path, road in cases:
        with path.open("rb") as stream:
            if road:
                pixels, _ = preparation.prepare(stream, 12)
            else:
                pixels = image_features(stream, 12)
        scores = reference(pixels[None])[0].astype("int16")
        prediction = int(scores.argmax())
        item = {"case": name, "input": path.name, "model": "image10", "label": CLASSES[prediction],
                "prediction": prediction, "scores": scores.tolist(),
                "score_names": list(CLASSES), "measurement": "host integer reference; not a board request"}
        if road:
            item["road"] = decide_road(preparation.last_selection, prediction)
            item["road_status"] = item["road"]["status"]
            item["road_reported_vehicle"] = item["road"]["report_vehicle"]
        results.append(item)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
