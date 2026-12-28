"""Arrange new side and aerial inputs beside the previously measured regression inputs."""

import argparse
from pathlib import Path
import sys

import numpy as np


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_aerial_vehicle_20261205"))
from prepare_aerial import read, write


def row(item, mode):
    return dict(source=item["source"], group=item["group"], photo=item["photo"],
                track=item.get("track", ""), camera=item["camera"], label=item["label"], view=mode,
                current_center=item.get("current_center_correct", item.get("current_center", "")),
                selected_center=item.get("selected_center_correct", item.get("selected_center", "")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--framing", type=Path, required=True)
    parser.add_argument("--geometry")
    parser.add_argument("--earlier", type=Path, required=True)
    parser.add_argument("--songdo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    picked = read(args.framing)[0]["mode"]
    views = list(dict.fromkeys(name for name in ("current", "selected", picked, args.geometry, "marked") if name))
    stacks, order = [], []
    for folder in args.input:
        entries = read(folder / "photos.csv")
        with np.load(folder / "inputs.npz") as archive:
            for view in views:
                stacks.append(archive[view])
                order.extend(row(item, view) for item in entries)
    for folder, filename, keep in (
        (args.earlier, "inputs.npz", ("ground",)),
        (args.songdo, "images.npz", ("current", "selected", "marked")),
    ):
        entries = read(folder / "photo_order.csv")
        chosen = [i for i, item in enumerate(entries) if item["view"] in keep]
        with np.load(folder / filename) as archive:
            stacks.append(archive["images"][chosen])
        order.extend(row(entries[i], entries[i]["view"]) for i in chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(stacks),
                        labels=[int(item["label"]) for item in order])
    write(args.out / "photo_order.csv", order)
    print(f"{len(order)} board inputs", flush=True)


if __name__ == "__main__":
    main()
