"""Select the matched weights, then compare board replays on unmodified photos."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from shutil import copyfile
from statistics import mean
from zipfile import ZipFile

import numpy as np

from train_scales import DOMAINS, FOCUS, table

MODES = ("center", "scale")
REPLAYS = (*MODES, "retain")
CLASSES = ("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
PREVIOUS = {"default": "default.csv", "original": "optimized_initial.csv", "outdoor": "optimized_outdoor.csv"}
COMPARE = (*PREVIOUS, *REPLAYS)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def select_retain(args):
    trials = args.trials / "retain"
    rows = read_csv(trials / "development.csv")
    initial = [read_csv(args.trials / folder / "development.csv")[0]
               for folder in ("scale_general_center", "scale_vehicle_center", "retain")]
    target = {source: max(int(row[source]) for row in initial) for source in DOMAINS}

    def rank(row):
        delta = [(int(row[source]) - target[source]) / int(row[source+"_n"]) for source in DOMAINS]
        return min(delta), mean(delta), int(row["cifar102_truck"])

    selected = max(rows[1:], key=rank)
    dest = args.out / "retain"
    dest.mkdir(exist_ok=True)
    for name in ("model.pt", "cifar_int8.h", "cifar_quadrants.npz"):
        copyfile(trials / selected["checkpoint"] / name, dest / name)
    table(args.out / "retain_selection.csv", [selected])
    print("Frozen on development only:", selected["checkpoint"], rank(selected), flush=True)


def prepare(args):
    boundaries = read_csv(args.previous_ranges)
    with np.load(args.previous) as source:
        images, labels = source["images"], source["labels"]
    index = len(labels)
    if int(boundaries[-1]["end_index_exclusive"]) != index:
        raise ValueError("Previous image ranges do not match the original hardware inputs")
    all_images, all_labels, groups = [images], [labels], []
    for name, archive in (("COCO full scenes", args.coco), ("Open Images full scenes", args.open)):
        with np.load(archive) as new:
            all_images.append(new["images"])
            all_labels.append(new["labels"])
            groups.append(new["groups"])
            end = index + len(new["labels"])
            boundaries.append(dict(source=name, first_index=index, end_index_exclusive=end))
            index = end
    for name, im, y in (("combined", all_images, all_labels),
                        ("fresh", all_images[1:], all_labels[1:])):
        np.savez_compressed(args.out/f"{name}.npz", images=np.concatenate(im), labels=np.concatenate(y))
    np.savez_compressed(args.out/"fresh_groups.npz", groups=np.concatenate(groups))
    table(args.out/"evaluation_sources.csv", boundaries)
    print("Board input", len(labels), "previous and", index-len(labels), "fresh photographs", flush=True)


def measures(group):
    scores = {}
    correct = {}
    for name, rows in group.items():
        correct[name] = np.asarray([row["label"] == row["final_prediction"] for row in rows], dtype=bool)
        scores[name+"_correct"] = int(correct[name].sum())
        scores[name+"_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
    for old, new in (("default","scale"), ("outdoor","scale"), ("center","scale"), ("original","scale"),
                     ("default","retain"), ("outdoor","retain"), ("scale","retain")):
        scores[old+"_to_"+new+"_gained"] = int((~correct[old] & correct[new]).sum())
        scores[old+"_to_"+new+"_lost"] = int((correct[old] & ~correct[new]).sum())
    return scores


def subset(group, indices):
    return {mode: [rows[i] for i in indices] for mode, rows in group.items()}


def class_errors(group):
    result = {}
    for mode, rows in group.items():
        wrong = Counter(int(row["final_prediction"]) for row in rows if row["label"] != row["final_prediction"])
        label, count = wrong.most_common(1)[0] if wrong else (None, 0)
        result[mode+"_most_common_error"] = CLASSES[label] if label is not None else ""
        result[mode+"_error_count"] = count
    return result


def join(args):
    for name in COMPARE:
        rows = read_csv(args.captures / f"primary_{name}.csv") + read_csv(args.captures / f"open_{name}.csv")
        for i, row in enumerate(rows):
            row["index"] = i
        table(args.out / f"{name}.csv", rows)


def summarize(args):
    boundaries = read_csv(args.ranges)
    old_count = int(boundaries[-3]["end_index_exclusive"])
    with ZipFile(args.archive) as source:
        merged = {name: list(csv.DictReader(source.read(member).decode("utf-8-sig").splitlines()))
                  for name, member in PREVIOUS.items()}
    for name in PREVIOUS:
        if len(merged[name]) != old_count:
            raise ValueError(f"{name} has a different number of previously replayed images")
        merged[name] += read_csv(args.captures / f"{name}.csv")
    for name in REPLAYS:
        merged[name] = read_csv(args.captures / f"{name}.csv")
    for i, rows in enumerate(zip(*merged.values(), strict=True)):
        if len({row["label"] for row in rows}) != 1:
            raise ValueError(f"Board comparison has differing class labels at image {i}")
    with np.load(args.groups) as source:
        cohorts = source["groups"]
    source_table, category_table, size_table = [], [], []
    for row in boundaries:
        name = row["source"]
        begin, end = (int(row[key]) for key in ("first_index","end_index_exclusive"))
        grouped = {mode: pictures[begin:end] for mode, pictures in merged.items()}
        source_table.append(dict(source=name, images=end-begin, **measures(grouped)))
        for j, label in enumerate(CLASSES):
            local = [i for i, item in enumerate(grouped["default"]) if item["label"] == str(j)]
            if not local:
                continue
            part = subset(grouped, local)
            category = dict(source=name, label=label, images=len(local), **measures(part), **class_errors(part))
            category_table.append(category)
            if begin >= old_count:
                for size in ("small","large"):
                    same = [i for i in local if cohorts[begin-old_count+i] == size]
                    if same:
                        portion = subset(grouped, same)
                        size_table.append(dict(source=name, label=label, size=size, images=len(same),
                                               **measures(portion), **class_errors(portion)))
    table(args.out / "board_by_source.csv", source_table)
    table(args.out / "board_by_class.csv", category_table)
    table(args.out / "board_by_subject_size.csv", size_table)
    for row in source_table:
        print(row["source"], row["images"], *(row[mode+"_correct"] for mode in COMPARE), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    specs = {
        "select-retain": ("trials","out"),
        "prepare": ("previous","previous-ranges","coco","open","out"),
        "join": ("captures","out"),
        "summarize": ("ranges","archive","groups","captures","out"),
    }
    for command, options in specs.items():
        handler = commands.add_parser(command)
        for name in options:
            handler.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"select-retain": select_retain, "prepare": prepare,
     "join": join, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
