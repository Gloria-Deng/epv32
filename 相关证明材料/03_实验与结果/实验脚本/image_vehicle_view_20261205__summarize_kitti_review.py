"""Report KITTI's official truck scores alongside the visual and drive-grouped checks."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from board_view import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    audit = {row["photo"]: row for row in read(args.review)}
    metadata = read(args.order)
    reports = []
    for path in args.captures:
        views = defaultdict(list)
        for item, result in zip(metadata, read(path), strict=True):
            if item["source"] != "KITTI" or item["label"] != "9":
                continue
            if item["label"] != result["label"]:
                raise ValueError(f"Incorrect board input at {item['photo']}")
            visual = audit[item["photo"]]["visual_observation"]
            right = result["final_prediction"] == item["label"]
            groups = ["official_truck"]
            if visual != "bus":
                groups.append("no_visible_buses")
            groups.append("without_bus_or_red_truck" if visual == "other_official_truck" else visual)
            for group in groups:
                views[item["view"], group].append((item["group"], right))
        for (view, subset), rows in sorted(views.items()):
            by_drive = defaultdict(list)
            for drive, right in rows:
                by_drive[drive].append(right)
            reports.append(dict(model=path.stem, view=view, subset=subset, frames=len(rows),
                                correct=sum(right for _, right in rows), drives=len(by_drive),
                                mean_drive_accuracy=round(mean(mean(x) for x in by_drive.values()), 5)))
    write(args.out, reports)


if __name__ == "__main__":
    main()
