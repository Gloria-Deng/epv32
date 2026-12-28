"""Prepare one image sequence and compare identical PYNQ-Z2 replay inputs."""

import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_vehicle_margin_20261205"))
from board_vehicle_rows import CLASSES, archived, load_csv, save_csv


MODELS = ("default", "outdoor", "road_rows", "small_base", "small_ordinary", "small_teachers",
          "road_ordinary", "road_teachers")
FRESH = ("FishEye8K", "VisDrone", "VisDrone validation", "BDD100K previously tested", "BDD100K new")


def read_dataset(path):
    with np.load(path) as data:
        return data["images"], data["labels"]


def prepare(args):
    limits = load_csv(BENCH/"image_context_20261205"/"board_ranges.csv")
    original = read_dataset(args.old)
    sequence = [original]
    start = len(original[1])

    def include(source, data):
        nonlocal start
        end = start+len(data[1])
        limits.append(dict(source=source, first_index=start, end_index_exclusive=end))
        sequence.append(data)
        start = end

    include("COCO full scenes", read_dataset(args.coco))
    include("Open Images full scenes", read_dataset(args.open))
    include("KITTI road", read_dataset(args.kitti))
    first_new = len(sequence)
    street_rows = load_csv(args.street/"expanded/photos.csv")
    street_x, street_y = read_dataset(args.street/"expanded/road.npz")
    np.testing.assert_array_equal(street_y[:len(street_rows)], [int(row["label"]) for row in street_rows])
    for source in FRESH[:3]:
        index = [i for i, row in enumerate(street_rows) if row["source"] == source]
        include(source, (street_x[index], street_y[index]))
    dash_x, dash_y = read_dataset(args.street/"dashcam/road.npz")
    count = len(load_csv(args.street/"dashcam/photos.csv"))
    include(FRESH[3], (dash_x[:count], dash_y[:count]))
    include(FRESH[4], read_dataset(args.holdout))
    for name, items in (("combined", sequence), ("fresh", sequence[first_new:]), ("new_bdd", sequence[-1:])):
        images, labels = zip(*items, strict=True)
        np.savez_compressed(args.out/f"{name}.npz", images=np.concatenate(images), labels=np.concatenate(labels))
    save_csv(args.out/"ranges.csv", limits)
    print(start, "photos, including", len(sequence[-1][1]), "new BDD holdout images", flush=True)


def references(board, before):
    context = BENCH/"image_context_20261205"/"board_per_image.zip"
    scales = BENCH/"image_subject_scale_20261205"/"board_per_image.zip"
    old = BENCH/"image_vehicle_margin_20261205"/"board_per_image.zip"
    street = BENCH/"image_road_views_20261205"
    fixed = {}
    with ZipFile(context) as base, ZipFile(scales) as photo, ZipFile(old) as road:
        kitti = before-len(archived(base, "default.csv"))-len(archived(photo, "primary_default.csv"))-len(archived(photo, "open_default.csv"))
        for mode, key in (("default", "default.csv"), ("outdoor", "optimized_outdoor.csv")):
            fixed[mode] = (archived(base, key)+archived(photo, f"primary_{mode}.csv")+
                           archived(photo, f"open_{mode}.csv")+archived(road, f"{mode}.csv")[:kitti])
        fixed["road_rows"] = archived(road, "retain_ordinary.csv")[:before]
    fixed["default"] += load_csv(board/"fresh_default.csv")
    for mode, ref in (("outdoor", "outdoor"), ("road_rows", "road_retained")):
        for directory, photos in ((street, street/"photos.csv"), (street/"dashcam", street/"dashcam"/"photos.csv")):
            with ZipFile(directory/"board_per_image.zip") as capture:
                fixed[mode] += archived(capture, f"{ref}.csv")[:len(load_csv(photos))]
        fixed[mode] += load_csv(board/f"new_{mode}.csv")
    return {**fixed, **{key: load_csv(board/f"{key}.csv") for key in MODELS[3:]}}


def counts(data, labels, positions):
    expected = labels[positions]
    record = {}
    correct = {}
    for mode, (predicted, cycles, conv2) in data.items():
        prediction = predicted[positions]
        good = prediction == expected
        correct[mode] = good
        record.update({f"{mode}_correct": int(good.sum()), f"{mode}_cycles": round(cycles[positions].mean(), 3),
                       f"{mode}_cycles_p95": round(np.percentile(cycles[positions], 95), 3),
                       f"{mode}_conv2": round(conv2[positions].mean(), 3),
                       f"{mode}_truck_as_car": int(((expected == 9) & (prediction == 1)).sum()),
                       f"{mode}_car_as_truck": int(((expected == 1) & (prediction == 9)).sum())})
    for mode in MODELS[4:]:
        for ref in ("small_base", "road_rows"):
            previous, current = correct[ref], correct[mode]
            record.update({f"{mode}_vs_{ref}_gained": int((~previous & current).sum()),
                           f"{mode}_vs_{ref}_lost": int((previous & ~current).sum())})
    return record


def summarize(args):
    limits = load_csv(args.board/"ranges.csv")
    before = next(int(row["first_index"]) for row in limits if row["source"] == FRESH[0])
    rows = references(args.board, before)
    _, labels = read_dataset(args.board/"combined.npz")
    captures = {}
    for mode, records in rows.items():
        np.testing.assert_array_equal([int(row["label"]) for row in records], labels, err_msg=mode)
        captures[mode] = tuple(np.array([int(row[key]) for row in records])
                               for key in ("final_prediction", "image_cycles", "conv2_cycles"))
    by_source, by_class = [], []
    for row in limits:
        start, end = (int(row[key]) for key in ("first_index", "end_index_exclusive"))
        all_ids = np.arange(start, end)
        by_source.append(dict(source=row["source"], images=len(all_ids), **counts(captures, labels, all_ids)))
        for target in np.unique(labels[all_ids]):
            local = all_ids[labels[all_ids] == target]
            by_class.append(dict(source=row["source"], category=CLASSES[target], images=len(local),
                                 **counts(captures, labels, local)))
    save_csv(args.out/"board_by_source.csv", by_source)
    save_csv(args.out/"board_by_class.csv", by_class)
    held = [row for row in load_csv(args.partitions) if row["partition"] == "holdout"]
    last = int(limits[-1]["first_index"])
    np.testing.assert_array_equal([int(row["label"]) for row in held], labels[last:])
    groups = list(dict.fromkeys(row["road_and_time"] for row in held))
    stories = []
    for group in groups:
        indices = np.array([last+i for i, row in enumerate(held) if row["road_and_time"] == group])
        for name, subset in (("all", indices), ("automobile", indices[labels[indices] == 1]),
                             ("truck", indices[labels[indices] == 9])):
            if len(subset):
                stories.append(dict(road_and_time=group, category=name, images=len(subset),
                                    **counts(captures, labels, subset)))
    save_csv(args.out/"new_bdd_by_road_and_time.csv", stories)
    for index, row in enumerate(held):
        for model, (predicted, _, _) in captures.items():
            row[f"{model}_prediction"] = CLASSES[predicted[last+index]]
    save_csv(args.out/"new_bdd_per_photo.csv", held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    branches = parser.add_subparsers(dest="command", required=True)
    for name, handler, options in (
        ("prepare", prepare, ("old", "coco", "open", "kitti", "street", "holdout", "out")),
        ("summarize", summarize, ("board", "partitions", "out")),
    ):
        mode = branches.add_parser(name)
        for option in options:
            mode.add_argument("--"+option, type=Path, required=True)
        mode.set_defaults(handler=handler)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.handler(args)


if __name__ == "__main__":
    main()
