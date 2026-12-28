"""Measure classification and localization separately on matched board inputs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_aerial_vehicle_20261205"))
from prepare_aerial import read, write


def index(order, capture):
    grouped = defaultdict(dict)
    for item, result in zip(order, read(capture), strict=True):
        if item["label"] != result["label"] or int(result["inference_count"]) != 1:
            raise ValueError(f"Unexpected board response for {item['photo']}")
        key = item["source"], item["group"], item["photo"], item["track"]
        grouped[key][item["view"]] = item, result
    return grouped


def metering(model, grouped, reference, sources):
    for picture, views in grouped.items():
        original = reference[picture]
        reference_view = "selected" if "selected" in original else "ground"
        before_item, before_result = original[reference_view]
        label = before_item["label"]
        before = before_result["final_prediction"] == label
        for view, (_, result) in views.items():
            good = result["final_prediction"] == label
            for row in (label, "all"):
                for block in ("all", picture[1]):
                    sources[(model, picture[0], block, view, row)].append(
                        (before, good, int(result["image_cycles"]), int(result["conv2_cycles"])))


def breakdown(model, grouped, geometry):
    detail = []
    overview = defaultdict(Counter)
    for picture, views in grouped.items():
        if "marked" not in views or picture not in geometry:
            continue
        truth = views["marked"][0]["label"]
        correct_marked = views["marked"][1]["final_prediction"] == truth
        for view in ("selected", "neutral_near"):
            if view not in views:
                continue
            result = views[view][1]
            actual = result["final_prediction"]
            correct = actual == truth
            on_target = int(geometry[picture][f"{view}_center_correct"])
            record = dict(model=model, source=picture[0], group=picture[1], photo=picture[2], track=picture[3],
                          view=view, label=truth, center_correct=on_target, automatic=actual,
                          marked=views["marked"][1]["final_prediction"])
            detail.append(record)
            for label in (truth, "all"):
                count = overview[record["source"], view, label]
                count["photos"] += 1
                count["center_correct"] += on_target
                count["automatic_correct"] += correct
                count["marked_correct"] += correct_marked
                count["marked_repairs"] += not correct and correct_marked
                count["marked_losses"] += correct and not correct_marked
                count["both_wrong"] += not correct and not correct_marked
    rows = [dict(model=model, source=source, view=view, label=label, **counts)
            for (source, view, label), counts in sorted(overview.items())]
    return rows, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--geometry", nargs="+", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    order = read(args.order)
    reference = index(order, args.reference)
    geometric = {}
    for path in args.geometry:
        for item in read(path):
            geometric[item["source"], item["group"], item["photo"], item["track"]] = item
    counts, diagnostics, pictures = defaultdict(list), [], []
    for model in args.model:
        name, path = model.split("=", 1)
        grouped = index(order, path)
        metering(name, grouped, reference, counts)
        group_rows, cases = breakdown(name, grouped, geometric)
        diagnostics.extend(group_rows)
        pictures.extend(cases)
    rows = []
    for (name, source, group, view, label), values in sorted(counts.items()):
        rows.append(dict(model=name, source=source, group=group, view=view, label=label, photos=len(values),
                         previous=sum(row[0] for row in values), correct=sum(row[1] for row in values),
                         repaired=sum(not before and after for before, after, _, _ in values),
                         lost=sum(before and not after for before, after, _, _ in values),
                         mean_cycles=round(mean(row[2] for row in values), 3),
                         conv2_cycles=round(mean(row[3] for row in values), 3)))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "board_by_group.csv", rows)
    write(args.out / "crop_effects.csv", diagnostics)
    write(args.out / "crop_samples.csv", pictures)


if __name__ == "__main__":
    main()
