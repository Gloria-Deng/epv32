#!/usr/bin/env python3
"""Write readable CSV quantiles from the measured training detector errors."""
from __future__ import annotations

from common import HERE, distribution, grouped, read_csv, write_csv


def main():
    rows = read_csv(HERE / "train_detection_targets.csv")
    matched = [row for row in rows if int(row["matched_iou_050"])]
    metrics = ("center_dx_px", "center_dy_px", "center_dx_over_gt_width", "center_dy_over_gt_height",
               "width_ratio", "height_ratio", "log_width_ratio", "log_height_ratio", "iou", "best_candidate_iou")
    output = []
    for scope, subset in [("all", matched), *[(source, group) for source, group in grouped(matched, "source").items()]]:
        for metric in metrics:
            output.append(dict(scope=scope, metric=metric, **distribution([float(row[metric]) for row in subset])))
    write_csv(HERE / "train_error_summary.csv", output)
    print(f"wrote {len(output)} distribution rows from {len(matched)} matched training targets", flush=True)


if __name__ == "__main__":
    main()
