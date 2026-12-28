"""Summarize exact FPGA predictions for each night scene and exposure treatment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def observations(order, paths):
    all_data = defaultdict(dict)
    for path in paths:
        for index, (row, board) in enumerate(zip(order, read(path), strict=True)):
            if int(board["index"]) != index or row["label"] != board["label"]:
                raise ValueError(f"Board output order differs at row {index} in {path.name}")
            entry = dict(row, center=int(row["center"]), truth=int(row["label"]),
                         correct=int(row["label"] == board["final_prediction"]),
                         prediction=int(board["final_prediction"]), cycles=int(board["image_cycles"]))
            key = tuple(row[name] for name in ("source", "group", "frame", "track", "target", "label"))
            all_data[path.stem][row["mode"], key] = entry
    return all_data


def metrics(models):
    parts = defaultdict(list)
    for model, data in models.items():
        for (mode, _), row in data.items():
            for group in ("all", row["group"]):
                for target in ("all", row["target"]):
                    parts[model, row["source"], group, target, mode, row["truth"]].append(row)
    summary = []
    for (model, source, group, target, mode, label), rows in sorted(parts.items()):
        correct = sum(row["correct"] for row in rows)
        centered = sum(row["center"] for row in rows)
        strict = sum(row["correct"] * row["center"] for row in rows)
        counts = Counter(row["prediction"] for row in rows if row["prediction"] != label)
        guess, frequency = counts.most_common(1)[0] if counts else ("", 0)
        summary.append(dict(model=model, source=source, group=group, target=target, mode=mode,
                            label=label, samples=len(rows), correct=correct, centers=centered,
                            located_and_correct=strict, most_common_error=guess, error_count=frequency,
                            mean_cycles=round(mean(row["cycles"] for row in rows), 3),
                            median_host_ms=round(median(float(row["host_ms"]) for row in rows), 3),
                            median_luma=round(median(float(row["luma"]) for row in rows), 2),
                            median_box_area=round(median(float(row["area"]) for row in rows), 6)))
    return summary


def changes(models):
    comparisons = [("aerial", "marked", "aerial", "dim_marked"),
                   ("truck", "marked", "truck", "dim_marked"),
                   ("truck", "automatic", "truck", "locator_gamma"),
                   ("truck", "automatic", "truck", "automatic_tone"),
                   ("truck", "automatic", "truck", "automatic_local"),
                   ("truck", "marked", "truck", "marked_local"),
                   ("night_truck_real", "automatic", "night_truck_real", "night_locator_640")]
    for model in models:
        if model.startswith("night_"):
            for mode in ("automatic", "marked"):
                comparisons.append(("truck", mode, model, mode))
                comparisons.append(("aerial", mode, model, mode))
                partner = model.removesuffix("_real") + "_synthetic"
                if model.endswith("_real") and partner in models:
                    comparisons.append((partner, mode, model, mode))
    deltas = []
    for earlier, old_mode, later, mode in comparisons:
        if earlier not in models or later not in models:
            continue
        groups = defaultdict(list)
        for (view, key), new in models[later].items():
            if view != mode or (old_mode, key) not in models[earlier]:
                continue
            old = models[earlier][old_mode, key]
            source, group, _, _, target, label = key
            for scope in ("all", group):
                for subject in ("all", target):
                    groups[source, scope, subject, label].append((old, new))
        for (source, group, target, label), rows in sorted(groups.items()):
            deltas.append(dict(before=earlier, before_view=old_mode, after=later, after_view=mode, source=source,
                               group=group, target=target, label=label, samples=len(rows),
                               before_correct=sum(x["correct"] for x, _ in rows),
                               after_correct=sum(y["correct"] for _, y in rows),
                               fixed=sum(not x["correct"] and y["correct"] for x, y in rows),
                               broken=sum(x["correct"] and not y["correct"] for x, y in rows),
                               before_located=sum(x["correct"] * x["center"] for x, _ in rows),
                               after_located=sum(y["correct"] * y["center"] for _, y in rows),
                               mean_cycles_delta=round(mean(y["cycles"] - x["cycles"] for x, y in rows), 3)))
    return deltas


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = observations(read(args.order), args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "board_summary.csv", metrics(models))
    write(args.out / "paired_changes.csv", changes(models))
    with ZipFile(args.out / "board_outputs.zip", "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        archive.write(args.order, "input_order.csv")
        for result in args.results:
            archive.write(result, result.name)


if __name__ == "__main__":
    main()
