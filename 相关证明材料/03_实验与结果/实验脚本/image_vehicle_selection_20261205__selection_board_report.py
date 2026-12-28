"""Compare matched board outputs for automatic and class-directed vehicle selection."""

from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile


KEYS = ("source", "group", "photo", "track", "target", "label")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cases(directory, board):
    outputs = defaultdict(dict)
    for i, (target, actual) in enumerate(zip(read(directory / "order.csv"), read(board), strict=True)):
        if actual["index"] != str(i) or actual["label"] != target["label"]:
            raise ValueError(f"Mismatch between board and subject at position {i}")
        key = tuple(target[k] for k in KEYS)
        center = int(target["center"])
        correct = int(actual["final_prediction"] == target["label"])
        wanted = "9" if target["mode"] == "requested_no_truck" else target["label"]
        confirmed = int(target["target_supported"] == "1" and actual["final_prediction"] == wanted)
        outputs[key][target["mode"]] = dict(target, center=center, correct=correct, strict=center * correct,
                                          confirmed=confirmed,
                                          prediction=actual["final_prediction"], cycles=int(actual["image_cycles"]),
                                          conv2_cycles=int(actual["conv2_cycles"]))
    return outputs


def summarize(outputs):
    pools = defaultdict(list)
    for record in outputs.values():
        for mode, row in record.items():
            for group in ("all", row["group"]):
                for target in ("all", row["target"]):
                    pools[row["source"], group, target, mode, row["label"]].append((record["auto"], row))
    result = []
    for (source, group, target, mode, label), rows in sorted(pools.items()):
        result.append(dict(source=source, group=group, target=target, mode=mode, label=label, samples=len(rows),
                           centered=sum(row["center"] for _, row in rows),
                           classified=sum(row["correct"] for _, row in rows),
                           centered_and_classified=sum(row["strict"] for _, row in rows),
                           confirmed=sum(row["confirmed"] for _, row in rows),
                           confirmed_and_centered=sum(row["confirmed"] * row["center"] for _, row in rows),
                           new_correct=sum(row["strict"] and not old["strict"] for old, row in rows),
                           new_error=sum(old["strict"] and not row["strict"] for old, row in rows),
                           classified_as_truck=sum(row["prediction"] == "9" for _, row in rows),
                           mean_cycles=round(mean(row["cycles"] for _, row in rows), 4),
                           conv2_cycles=min(row["conv2_cycles"] for _, row in rows)))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = cases(args.inputs, args.board)
    write(args.out / "board_by_camera.csv", summarize(outputs))
    write(args.out / "board_per_vehicle.csv", [row for group in outputs.values() for row in group.values()])
    with ZipFile(args.out / "board_outputs.zip", "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        archive.write(args.inputs / "order.csv", "order.csv")
        archive.write(args.board, "board.csv")


if __name__ == "__main__":
    main()
