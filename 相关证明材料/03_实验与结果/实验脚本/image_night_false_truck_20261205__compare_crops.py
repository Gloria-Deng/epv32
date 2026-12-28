"""Summarize paired PYNQ-Z2 outputs by recording and by vehicle."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from fit_crops import count_scene_results, read, write


def summarize(group, rows, board, name):
    pools = {"all": list(range(len(rows)))}
    cameras = defaultdict(list)
    for i, (row, result) in enumerate(zip(rows, board, strict=True)):
        if row["label"] != result["label"] or result["index"] != str(i):
            raise ValueError(f"{group}, {name}: unexpected class or row number at {i}")
        cameras[row["source"], row["group"]].append(i)
    pools.update({" / ".join(key): positions for key, positions in sorted(cameras.items())})
    score = np.array([int(row["final_prediction"]) for row in board])
    for camera, selected in pools.items():
        cycles = [int(board[i]["image_cycles"]) for i in selected]
        second = [int(board[i]["conv2_cycles"]) for i in selected]
        yield dict(dataset=group, model=name, camera=camera, inferences=len(selected),
                   **count_scene_results([rows[i] for i in selected], score[selected]),
                   mean_image_cycles=round(mean(cycles), 6), min_conv2=min(second), max_conv2=max(second))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("previous", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    datasets = {"previous": args.previous, "independent": args.work / "independent",
                "independent_truck": args.work / "independent_truck"}
    args.out.mkdir(parents=True, exist_ok=True)
    results, changed = [], []
    with ZipFile(args.out / "board_outputs.zip", "w", ZIP_DEFLATED, compresslevel=7) as archive:
        for group, directory in datasets.items():
            order = directory / "order.csv"
            rows = read(order)
            archive.write(order, f"{group}/order.csv")
            baseline = read(args.work / f"{group}_current.csv")
            for weight in ("current", "night_truck_jittered", "night_truck_localized",
                           "small_ordinary_plain_extra_side_jittered", "small_ordinary_plain_extra_side_localized"):
                board = args.work / f"{group}_{weight}.csv"
                values = read(board)
                results.extend(summarize(group, rows, values, weight))
                archive.write(board, f"{group}/{weight}.csv")
                for row, old, new in zip(rows, baseline, values, strict=True):
                    if old["final_prediction"] == new["final_prediction"] or row["mode"] == "automatic_alternative":
                        continue
                    changed.append(dict(dataset=group, model=weight,
                                        **{key: row.get(key, "") for key in
                                           ("source", "group", "photo", "frame", "track", "label", "mode",
                                            "center", "coverage", "target_supported")},
                                        previous_prediction=old["final_prediction"],
                                        candidate_prediction=new["final_prediction"]))
    write(args.out / "board_by_camera.csv", results)
    write(args.out / "changed_predictions.csv", changed)


if __name__ == "__main__":
    main()
