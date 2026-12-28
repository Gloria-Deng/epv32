#!/usr/bin/env python3
"""Evaluate the frozen road readout on task-5's real and perturbed detector crops."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TASK5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day11_detection_crop"
WORK = Path("E:/codexproject/day11_road_head")
sys.path.insert(0, str(HERE))
from run_experiment import (BASE, CLASSES, concat, features, metrics, predict_variants,
                            read_csv, road_file, write_csv, write_json)
from train_cifar_multiview import read_bundle
from train_cifar_int8 import build_model


def main():
    inputs = read_csv(TASK5 / "crop_inputs.csv")
    rgb = np.load(TASK5 / "crop_rgb.npz", allow_pickle=False)
    params, head = read_bundle(BASE)
    with np.load(HERE / "road_readout.npz", allow_pickle=False) as data:
        rw, rb = data["weights"], data["bias"]
    with np.load(HERE / "bias10.npz", allow_pickle=False) as data:
        delta = data["delta"]
    old_path = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz"
    with np.load(old_path, allow_pickle=False) as old:
        ow, ob = old["weight"], old["bias"]
    rows, samples = [], []
    for view in ("manual_pixel_training", "detector_matched", "detector_auto", "perturbed_train_error"):
        eligible = [r for r in inputs if view == "manual_pixel_training" or view == "perturbed_train_error" or int(r[f"{view}_available"])]
        fs, ss = features(rgb[view], params, head)
        labels = np.asarray([int(r["label"]) for r in eligible])
        predictions, votes = predict_variants(ss, fs, delta, rw, rb, ow, ob)
        for method, pred in predictions.items():
            rows.append(dict(view=view, method=method, **metrics(labels, pred)))
            for i, row in enumerate(eligible):
                samples.append(dict(view=view, method=method, target_id=row["target_id"], source=row["source"],
                                    label=int(labels[i]), prediction=int(pred[i]), correct=int(pred[i] == labels[i]),
                                    road_vote_car=int(votes[i, 0]), road_vote_truck=int(votes[i, 1]), road_vote_other=int(votes[i, 2])))
        print(view, {m: int((p == labels).sum()) for m, p in predictions.items()}, flush=True)
    write_csv(HERE / "crop_metrics.csv", rows)
    write_csv(HERE / "crop_per_sample.csv", samples)
    # Offline teacher comparison on the same 32x32 crop pixels.
    model = build_model()
    model.load_state_dict(torch.load(ROOT / "03_实验与结果/results/bench/cifar_float_state.pt", map_location="cpu", weights_only=True))
    model.eval()
    teacher_rows = []
    with torch.inference_mode():
        for view in ("manual_pixel_training", "detector_matched", "perturbed_train_error"):
            eligible = [r for r in inputs if view in {"manual_pixel_training", "perturbed_train_error"} or int(r[f"{view}_available"])]
            pred = []
            for batch in torch.from_numpy(rgb[view]).float().div(127.5).sub(1).permute(0, 3, 1, 2).split(256):
                pred.append(model(batch.contiguous(memory_format=torch.channels_last)).argmax(1).numpy())
            pred = np.concatenate(pred)
            labels = np.asarray([int(r["label"]) for r in eligible])
            teacher_rows.append(dict(view=view, total=len(labels), teacher32_correct=int((pred == labels).sum()),
                                     car_correct=int(((pred == 1) & (labels == 1)).sum()), car_total=int((labels == 1).sum()),
                                     truck_correct=int(((pred == 9) & (labels == 9)).sum()), truck_total=int((labels == 9).sum())))
    write_csv(HERE / "crop_teacher32.csv", teacher_rows)
    write_json(HERE / "crop_evaluation.json", dict(source=str(TASK5), source_read_only=True,
                                                  detector_matched_is_oracle_association=True,
                                                  detector_auto_is_actual_selection=True,
                                                  no_vehicle_confirmed_available=False))


if __name__ == "__main__":
    main()
