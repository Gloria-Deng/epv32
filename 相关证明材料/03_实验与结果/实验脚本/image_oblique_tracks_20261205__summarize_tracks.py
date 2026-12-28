"""Summarize vehicle localisation and board classification on the same subjects."""

from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def attach(input_dir, weight):
    measured = read(input_dir / f"{weight}.csv")
    notes = read(input_dir / "visdrone/order.csv")
    for i, (annotation, result) in enumerate(zip(notes, measured, strict=True)):
        if int(result["index"]) != i or result["label"] != annotation["label"]:
            raise ValueError(f"Board output is out of order at input {i}")
        yield dict(annotation, weight=weight, center=int(annotation["center"]),
                   correct=int(result["final_prediction"] == annotation["label"]),
                   prediction=result["final_prediction"], cycles=int(result["image_cycles"]))


def recount(rows):
    summary = []
    for (weight, group, target, label), photos in sorted(rows.items()):
        modes = defaultdict(list)
        for row in photos:
            modes[row["mode"]].append(row)
        reference = modes["published"]
        for mode, selected in modes.items():
            pairs = list(zip(reference, selected, strict=True))
            if any((a["group"], a["track"]) != (b["group"], b["track"]) for a, b in pairs):
                raise ValueError("Framing comparisons must use the same vehicles")
            hits = sum(row["center"] for row in selected)
            right = sum(row["correct"] for row in selected)
            summary.append(dict(weight=weight, camera=group, target=target, label=label, mode=mode,
                                vehicles=len(selected), center_hits=hits, correct=right,
                                correct_with_center=sum(row["correct"] * row["center"] for row in selected),
                                recovered=sum(b["correct"] and not a["correct"] for a, b in pairs),
                                regressed=sum(a["correct"] and not b["correct"] for a, b in pairs),
                                median_host_ms=round(median(float(row["host_ms"]) for row in selected), 3),
                                mean_board_cycles=round(mean(row["cycles"] for row in selected), 3)))
    return summary


def measure(pairs):
    totals = []
    score_groups = ("original_", "flip_", "final_")
    classes = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
    scores = tuple(prefix + label for prefix in score_groups for label in classes)
    for name, old_path, new_path in pairs:
        old, new = read(old_path), read(new_path)
        groups = {"all": list(zip(old, new, strict=True))}
        if name.startswith("official") and len(old) == 21469:
            groups["cifar10"] = groups["all"][:10000]
        for dataset, actual in groups.items():
            if any(any(a[k] != b[k] for k in ("index", "label", "flipped", *scores)) for a, b in actual):
                raise ValueError(f"Input, scores or mirror decision differ on {name} {dataset}")
            cycles = [int(a["image_cycles"]) - int(b["image_cycles"]) for a, b in actual]
            totals.append(dict(mode=name, dataset=dataset, images=len(actual),
                               correct=sum(b["label"] == b["final_prediction"] for _, b in actual),
                               old_conv2=min(int(a["conv2_cycles"]) for a, _ in actual),
                               new_conv2=min(int(b["conv2_cycles"]) for _, b in actual),
                               old_cycles=round(mean(int(a["image_cycles"]) for a, _ in actual), 4),
                               new_cycles=round(mean(int(b["image_cycles"]) for _, b in actual), 4),
                               mean_saved=round(mean(cycles), 4), least=min(cycles), most=max(cycles)))
    return totals


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", nargs=3, action="append", default=[],
                        metavar=("NAME", "BEFORE_CSV", "AFTER_CSV"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    individual = []
    groups = defaultdict(list)
    for weight in ("aerial", "truck"):
        rows = list(attach(args.tracks, weight))
        individual.extend(rows)
        for row in rows:
            for key in ("all", row["angle"], row["group"]):
                for target in ("all", row["target"]):
                    for label in ("all", row["label"]):
                        groups[weight, key, target, label].append(row)
    table = recount(groups)
    write(args.out / "board_by_camera.csv", table)
    write(args.out / "board_per_vehicle.csv", individual)
    for row in table:
        if row["camera"] in ("side", "all") and row["target"] in ("all", "primary"):
            if row["label"] == "all" or (row["camera"] == "side" and row["label"] == "9"):
                print(row)
    if args.compare:
        pairs = [(name, Path(old), Path(new)) for name, old, new in args.compare]
        write(args.out / "conv2_board.csv", measure(pairs))
    with ZipFile(args.out / "board_outputs.zip", "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for name in ("order.csv", "inputs.npz"):
            archive.write(args.tracks / "visdrone" / name, f"visdrone/{name}")
        for name in ("aerial.csv", "truck.csv"):
            archive.write(args.tracks / name, f"visdrone/{name}")
        for name, old, new in args.compare:
            archive.write(old, f"{name}/before.csv")
            archive.write(new, f"{name}/after.csv")


if __name__ == "__main__":
    main()
