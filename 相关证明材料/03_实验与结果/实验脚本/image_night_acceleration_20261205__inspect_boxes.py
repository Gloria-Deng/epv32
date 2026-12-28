"""Count visible candidate boxes separately from the box picked for classification."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from compare_runtime import originals, decoded_rgb, geometries, read, write
from aerovision_locator import AERIAL_INPUT, VisDroneLocator


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("night", "previous", "model", "paired-order", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    chosen = {(r["source"], r["group"], r["photo"], r["track"], r["target"], r["label"]): int(r["center"])
              for r in read(args.paired_order) if r["mode"] == "directml"}
    model = VisDroneLocator(args.model, directml_device=args.device, input_size=AERIAL_INPUT)
    records = []
    for path, targets in originals(args.night, args.previous).items():
        with Image.open(path) as opened:
            boxes, scores = model.proposals(decoded_rgb(opened), AERIAL_INPUT)
        for row, truth in targets:
            key = tuple(row[name] for name in ("source", "group", "photo", "track", "target", "label"))
            hits = [float(score) for box, score in zip(boxes, scores, strict=True)
                    if geometries(truth, (*box, .20), .20)[1]]
            x, y, w, h = truth
            visible = .12 <= x + w / 2 <= .88 and .12 <= y + h / 2 <= .88
            records.append(dict(row, in_locator_view=int(visible), selected=chosen[key],
                                candidate_any=int(bool(hits)), candidate_accepted=int(max(hits, default=0) >= .20),
                                best_confidence=round(max(hits, default=0), 6),
                                area=round(w * h, 7)))
    grouped = defaultdict(list)
    for row in records:
        for group in ("all", row["group"]):
            grouped[row["source"], group, row["label"]].append(row)
    summary = []
    for (source, group, label), rows in sorted(grouped.items()):
        counts = {k: sum(row[k] for row in rows) for k in
                  ("in_locator_view", "selected", "candidate_any", "candidate_accepted")}
        summary.append(dict(source=source, group=group, label=label, targets=len(rows), **counts,
                            median_area=round(np.median([row["area"] for row in rows]), 7)))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "box_candidates.csv", records)
    write(args.out / "candidate_summary.csv", summary)


if __name__ == "__main__":
    main()
