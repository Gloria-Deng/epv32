"""Collect the best development candidate from each constrained method."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = (
    "selection_full",
    "selection_rows",
    "selection_rows_cat_targeted",
    "selection_rows_cat_weighted",
    "selection_bias_cat_base",
    "selection_bias_cat_targeted",
    "selection_bias_cat_freezecar",
    "selection_grid_cat",
    "selection_interpolate_cat",
)


def main():
    rows = []
    for method in METHODS:
        path = HERE / method / "selection.json"
        if not path.is_file():
            continue
        choice = json.loads(path.read_text(encoding="utf-8"))["choice"]
        row = dict(method=method, candidate=choice.get("candidate", choice.get("state")),
                   passes=choice["passes"], truck_gain=choice.get("truck_gain"),
                   cifar=choice.get("cifar", choice.get("cifar_all")),
                   cifar102=choice.get("cifar102", choice.get("cifar102_all")),
                   stl=choice.get("stl", choice.get("stl_all")),
                   coco=choice.get("coco", choice.get("coco_all")),
                   cifar102_truck=choice.get("cifar102_truck", choice.get("cifar102_9")),
                   cifar102_cat=choice.get("cifar102_cat", choice.get("cifar102_3")),
                   cifar102_dog=choice.get("cifar102_dog", choice.get("cifar102_5")),
                   stl_cat=choice.get("stl_cat", choice.get("stl_3")),
                   stl_dog=choice.get("stl_dog", choice.get("stl_5")),
                   coco_cat=choice.get("coco_cat", choice.get("coco_3")),
                   coco_dog=choice.get("coco_dog", choice.get("coco_5")),
                   coco_truck=choice.get("coco_truck", choice.get("coco_9")))
        rows.append(row)
    with (HERE / "development_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
