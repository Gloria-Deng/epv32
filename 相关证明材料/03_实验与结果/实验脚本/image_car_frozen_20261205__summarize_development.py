"""Collect car-frozen development and refinement decisions."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("fit_base", "fit_cat_start", "bias_cat", "fit_truck_only", "refine_truck", "refine_truck_r1")


def main():
    rows = []
    for method in METHODS:
        path = HERE / method / "selection.json"
        if not path.is_file():
            continue
        choice = json.loads(path.read_text(encoding="utf-8"))["choice"]
        row = dict(method=method, candidate=choice.get("candidate", choice.get("amount")),
                   passes=choice["passes"], truck_gain=choice.get("truck_gain"),
                   cifar=choice.get("cifar", choice.get("cifar_all")),
                   cifar102=choice.get("cifar102", choice.get("cifar102_all")),
                   stl=choice.get("stl", choice.get("stl_all")),
                   coco=choice.get("coco", choice.get("coco_all")),
                   cifar102_truck=choice.get("cifar102_truck", choice.get("cifar102_9")),
                   car_ok=choice.get("car_ok"),
                   history_pass=choice.get("history_pass"),
                   min_history_delta=choice.get("min_history_delta"))
        rows.append(row)
    with (HERE / "development_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
