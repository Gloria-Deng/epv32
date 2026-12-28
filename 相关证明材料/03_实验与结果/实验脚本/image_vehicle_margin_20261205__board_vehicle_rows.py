"""Pack the same road views for PYNQ-Z2 and summarize paired predictions."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np


VIEWS = ("full", "box", "blur")
PARENTS = ("outdoor", "retain")
EXPERIMENTS = tuple(f"{parent}_{mode}" for parent in PARENTS for mode in ("ordinary", "hard"))
CONTROLS = {"default": "default.csv", "original": "optimized_initial.csv", "outdoor": "optimized_outdoor.csv"}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def load_csv(path):
    return list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pack(args):
    ranges = load_csv(args.ranges)
    paths = [args.previous, args.coco, args.open, *(args.road/f"kitti_{name}.npz" for name in VIEWS)]
    names = ("COCO full scenes", "Open Images full scenes", *(f"KITTI {view}" for view in VIEWS))
    photos, labels = [], []
    position = 0
    for path in paths:
        with np.load(path) as data:
            photos.append(data["images"])
            labels.append(data["labels"])
        position += len(labels[-1])
        if len(photos) > 1:
            ranges.append(dict(source=names[len(photos)-2], first_index=position-len(labels[-1]),
                               end_index_exclusive=position))
        elif position != int(ranges[-1]["end_index_exclusive"]):
            raise ValueError("Previous image count differs from recorded board ranges")
    for name, offset in (("combined", 0), ("road", 3)):
        np.savez_compressed(args.out/f"{name}.npz", images=np.concatenate(photos[offset:]),
                            labels=np.concatenate(labels[offset:]))
    save_csv(args.out/"ranges.csv", ranges)
    print(position, "images including", len(labels[3]), "independent KITTI photographs")


def archived(path, member):
    return list(csv.DictReader(path.read(member).decode("utf-8-sig").splitlines()))


def controls(context, scale, captures):
    with ZipFile(context) as older, ZipFile(scale) as newer:
        aligned = {mode: archived(older, filename) + archived(newer, f"primary_{mode}.csv")
                   + archived(newer, f"open_{mode}.csv") for mode, filename in CONTROLS.items()}
        aligned["retain"] = archived(newer, "primary_retain.csv") + archived(newer, "open_retain.csv")
    return {mode: values + load_csv(captures/f"{mode}.csv") for mode, values in aligned.items()}


def metrics(rows, indices):
    result, predictions = {}, {}
    truth = np.array([int(rows["default"][i]["label"]) for i in indices])
    for name, records in rows.items():
        chosen = [records[i] for i in indices]
        prediction = np.array([int(row["final_prediction"]) for row in chosen])
        correct = prediction == truth
        image = np.array([int(row["image_cycles"]) for row in chosen])
        conv2 = np.array([int(row["conv2_cycles"]) for row in chosen])
        result.update({f"{name}_correct": int(correct.sum()), f"{name}_cycles": round(image.mean(), 3),
                       f"{name}_conv2": round(conv2.mean(), 3),
                       f"{name}_car_as_truck": int(((truth == 1) & (prediction == 9)).sum()),
                       f"{name}_truck_as_car": int(((truth == 9) & (prediction == 1)).sum())})
        predictions[name] = correct
    for mode in EXPERIMENTS:
        parent = mode.split("_")[0]
        old, new = predictions[parent], predictions[mode]
        result.update({f"{mode}_gained": int((~old & new).sum()), f"{mode}_lost": int((old & ~new).sum())})
    return result


def compare_views(rows, photos, full, target, out):
    result = []
    for name, records in rows.items():
        before = records[full:full+len(photos)]
        for index, view in enumerate(VIEWS[1:], start=1):
            left = full+index*len(photos)
            after = records[left:left+len(photos)]
            for label, group in ((None, "all"), (1, "automobile"), (9, "truck")):
                for size in ("all", "small", "large"):
                    matched = [(row, b, a) for row, b, a in zip(photos, before, after, strict=True)
                               if (label is None or int(row["label"]) == label)
                               and (size == "all" or row["group"] == size)]
                    if not matched:
                        continue
                    b = np.array([prior["final_prediction"] == row["label"] for row, prior, _ in matched])
                    a = np.array([changed["final_prediction"] == row["label"] for row, _, changed in matched])
                    result.append(dict(model=name, view=view, category=group, size=size, images=len(matched),
                                       ordinary_correct=int(b.sum()), changed_correct=int(a.sum()),
                                       gained=int((~b & a).sum()), lost=int((b & ~a).sum())))
    save_csv(out/"road_view_comparison.csv", result)
    diagnostics = []
    for i, photo in enumerate(photos):
        row = dict(photo)
        for name in rows:
            for view, start in target.items():
                entry = rows[name][start+i]
                row.update({f"{name}_{view}_prediction": CLASSES[int(entry["final_prediction"])],
                            f"{name}_{view}_car_minus_truck": int(entry["final_automobile"])-int(entry["final_truck"])})
        diagnostics.append(row)
    save_csv(out/"road_per_photo.csv", diagnostics)


def use_drives(devkit, photos):
    with ZipFile(devkit) as source:
        order = source.read("mapping/train_rand.txt").decode("ascii").strip().split(",")
        mapping = source.read("mapping/train_mapping.txt").decode("ascii").splitlines()
    for photo in photos:
        raw = mapping[int(order[int(photo["photo_id"])])-1]
        _, drive, frame = raw.split()
        photo.update(drive=drive, frame=frame)


def by_drive(rows, photos, start, out):
    drives = defaultdict(list)
    for i, photo in enumerate(photos):
        drives[photo["drive"], "all"].append(start+i)
        drives[photo["drive"], photo["category"]].append(start+i)
    save_csv(out/"road_by_drive.csv", [
        dict(drive=drive, category=category, images=len(indices), **metrics(rows, indices))
        for (drive, category), indices in sorted(drives.items())
    ])


def summarize(args):
    ranges = load_csv(args.captures/"ranges.csv")
    rows = controls(args.context, args.scale, args.captures)
    rows.update({mode: load_csv(args.captures/f"{mode}.csv") for mode in EXPERIMENTS})
    with np.load(args.captures/"combined.npz") as dataset:
        for name, capture in rows.items():
            np.testing.assert_array_equal([int(row["label"]) for row in capture], dataset["labels"], err_msg=name)
    photos = load_csv(args.road/"kitti_photos.csv")
    sources, classes, sizes, lookup = [], [], [], {}
    for row in ranges:
        source = row["source"]
        start, end = int(row["first_index"]), int(row["end_index_exclusive"])
        sources.append(dict(source=source, images=end-start, **metrics(rows, range(start, end))))
        is_road = source.startswith("KITTI ")
        if is_road:
            lookup[source.split()[1]] = start
        truth = [int(entry["label"]) for entry in rows["default"][start:end]]
        for label in sorted(set(truth)):
            indices = [start+i for i, value in enumerate(truth) if value == label]
            classes.append(dict(source=source, category=CLASSES[label], images=len(indices), **metrics(rows, indices)))
            if is_road:
                for size in ("small", "large"):
                    same = [i for i in indices if photos[i-start]["group"] == size]
                    if same:
                        sizes.append(dict(source=source, category=CLASSES[label], size=size,
                                          images=len(same), **metrics(rows, same)))
    save_csv(args.out/"board_by_source.csv", sources)
    save_csv(args.out/"board_by_class.csv", classes)
    save_csv(args.out/"board_by_road_size.csv", sizes)
    if args.kitti_devkit:
        use_drives(args.kitti_devkit, photos)
        by_drive(rows, photos, lookup["full"], args.out)
    compare_views(rows, photos, lookup["full"], lookup, args.out)


def main():
    command = argparse.ArgumentParser(description=__doc__)
    modes = command.add_subparsers(dest="mode", required=True)
    for name, function, paths in (
        ("pack", pack, ("previous", "ranges", "coco", "open", "road", "out")),
        ("summarize", summarize, ("context", "scale", "captures", "road", "out")),
    ):
        parser = modes.add_parser(name)
        for path in paths:
            parser.add_argument("--"+path, type=Path, required=True)
        if name == "summarize":
            parser.add_argument("--kitti-devkit", type=Path)
        parser.set_defaults(function=function)
    args = command.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.function(args)


if __name__ == "__main__":
    main()
