#!/usr/bin/env python3
"""Summarize crop resolution, quantization error, and class-score margins."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    predictions = pd.read_csv(HERE / "predictions.csv")
    resolution = pd.read_csv(HERE / "resolution_metrics.csv")
    data = predictions.merge(resolution, on=["schema", "road_target_id", "variant", "source", "label", "correct"])
    metrics = ["vehicle_short_side_32", "vehicle_short_side_12", "downsample_mae_32_to_12", "quantization_mae", "car_truck_margin"]
    grouped = data.groupby(["schema", "variant", "source", "correct"])[metrics].agg(["mean", "median", "count"])
    grouped.columns = [f"{name}_{stat}" for name, stat in grouped.columns]
    grouped.reset_index().to_csv(HERE / "resolution_summary.csv", index=False)
    night = data[(data["schema"] == "corrected") & (data["source"] == "traffic")].groupby(["variant", "correct"])[metrics].agg(["mean", "median", "count"])
    night.columns = [f"{name}_{stat}" for name, stat in night.columns]
    night.reset_index().to_csv(HERE / "night_resolution_summary.csv", index=False)
    correlations = {}
    for variant in sorted(data["variant"].unique()):
        rows = data[(data["schema"] == "corrected") & (data["variant"] == variant)]
        correlations[variant] = {
            "correct_vs_downsample_mae": float(rows["correct"].corr(rows["downsample_mae_32_to_12"])),
            "correct_vs_short_side_12": float(rows["correct"].corr(rows["vehicle_short_side_12"])),
            "correct_vs_car_truck_margin": float(rows["correct"].corr(rows["car_truck_margin"]))}
    result = dict(correlations=correlations,
                  note="Correlations are descriptive on 333 targets and do not establish causation. Crop semantics and context change together with geometry.")
    (HERE / "resolution_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
