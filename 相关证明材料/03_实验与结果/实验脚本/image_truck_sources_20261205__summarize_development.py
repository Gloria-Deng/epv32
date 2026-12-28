"""Collect expanded-source development decisions across training recipes."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("selection_vehicle", "selection_formal", "selection_conservative", "selection_basecal",
           "selection_fixedcar", "interpolate_conservative", "interpolate_basecal_fine", "interpolate_micro")


def main():
    rows = []
    for method in METHODS:
        path = HERE / method / "selection.json"
        if not path.is_file():
            continue
        choice = json.loads(path.read_text(encoding="utf-8"))["choice"]
        row = dict(method=method, candidate=choice.get("candidate", choice.get("alpha")),
                   passes=choice["passes"],
                   cifar=choice.get("cifar_all"), cifar102=choice.get("cifar102_all"),
                   stl=choice.get("stl_all"), coco=choice.get("coco_all"),
                   coco_new=choice.get("coco_new_all"), bdd=choice.get("bdd_all"),
                   visdrone=choice.get("visdrone_all"), uavdt=choice.get("uavdt_all"),
                   coco_new_truck_gain=choice.get("truck_gain_coco_new"),
                   bdd_truck_gain=choice.get("truck_gain_bdd"),
                   visdrone_truck_gain=choice.get("truck_gain_visdrone"),
                   uavdt_truck_gain=choice.get("truck_gain_uavdt"))
        rows.append(row)
    with (HERE / "development_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
