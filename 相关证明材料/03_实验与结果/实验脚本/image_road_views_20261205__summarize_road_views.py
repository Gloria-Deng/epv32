"""Compare fixed-weight board runs and attribute crop effects to source and camera."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np


MODELS = ("default", "outdoor", "road_trained", "road_retained")
VIEWS = ("ordinary", "center_zoom", "detail_crop", "label_crop")
NAMES = {1: "automobile", 9: "truck"}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grouped(photos, key):
    groups = defaultdict(list)
    for i, item in enumerate(photos):
        groups[key(item)].append(i)
    return groups


def statistics(records, indices, mode, view, truth):
    before = [records[mode, "ordinary"][i] for i in indices]
    after = [records[mode, view][i] for i in indices]
    old = np.array([row["final_prediction"] for row in before])
    new = np.array([row["final_prediction"] for row in after])
    expected = truth[indices]
    was_right, is_right = old == expected, new == expected
    return dict(model=mode, view=view, images=len(indices), ordinary_correct=int(was_right.sum()),
                correct=int(is_right.sum()), gained=int((~was_right & is_right).sum()),
                lost=int((was_right & ~is_right).sum()),
                truck_as_car=int(((expected == "9") & (new == "1")).sum()),
                car_as_truck=int(((expected == "1") & (new == "9")).sum()),
                cycles_mean=round(mean(int(row["image_cycles"]) for row in after), 3),
                cycles_p95=float(np.percentile([int(row["image_cycles"]) for row in after], 95)),
                conv2_mean=round(mean(int(row["conv2_cycles"]) for row in after), 3))


def compare(photos, records, models, out):
    labels = np.array([photo["label"] for photo in photos])
    by_source = grouped(photos, lambda row: row["source"])
    by_camera = grouped(photos, lambda row: (row["source"], row["camera"]))
    by_size = grouped(photos, lambda row: (row["source"], NAMES[int(row["label"])],
                                          "small" if float(row["area"]) <= .15 else "large"))
    for file, grouping, columns, classes in (
        ("board_by_source.csv", {(source,): ids for source, ids in by_source.items()}, ("source",), True),
        ("board_by_camera.csv", by_camera, ("source", "camera"), True),
        ("board_by_size.csv", by_size, ("source", "class", "size"), False),
    ):
        summary = []
        for name, ids in grouping.items():
            section = dict(zip(columns, name, strict=True))
            cohorts = [(section, ids)]
            if classes:
                cohorts = [(dict(section, category="all"), ids)]
                for label, group in NAMES.items():
                    subset = [index for index in ids if int(labels[index]) == label]
                    if subset:
                        cohorts.append((dict(section, category=group), subset))
            for group, subset in cohorts:
                summary.extend(dict(group, **statistics(records, subset, model, view, labels))
                               for model in models for view in VIEWS)
        save(out/file, summary)
    per_photo = []
    for i, row in enumerate(photos):
        item = dict(row)
        for (model, view), group in records.items():
            item[f"{model}_{view}"] = group[i]["final_prediction"]
        per_photo.append(item)
    save(out/"per_photo.csv", per_photo)


def time_summary(samples, out):
    groups = grouped(samples, lambda row: row["source"])
    result = []
    for source, indices in groups.items():
        ordinary = [float(samples[index]["ordinary_ms"]) for index in indices]
        detail = [float(samples[index]["detail_ms"]) for index in indices]
        result.append(dict(source=source, images=len(indices), ordinary_median_ms=median(ordinary),
                           detail_median_ms=median(detail),
                           preparation_increase_median_ms=median([b-a for a, b in zip(ordinary, detail, strict=True)])))
    save(out/"processing_time.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=(*MODELS, "cifar102"), default=MODELS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    photos = load(args.board/"photos.csv")
    ranges = load(args.board/"ranges.csv")
    records = {}
    truth = [photo["label"] for photo in photos]
    for model in args.models:
        output = load(args.board/f"{model}.csv")
        for part in ranges:
            selected = output[int(part["first"]):int(part["last"])]
            if [row["label"] for row in selected] != truth or any(row["inference_count"] != "1" for row in selected):
                raise ValueError(f"The capture must use one inference on each shared input: {model}, {part['view']}")
            records[model, part["view"]] = selected
    compare(photos, records, args.models, args.out)
    time_summary(load(args.board/"host_preprocess.csv"), args.out)


if __name__ == "__main__":
    main()
