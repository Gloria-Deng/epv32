#!/usr/bin/env python3
"""Export every generic-mode INT8 score without recomputing or changing it."""
from __future__ import annotations

import numpy as np

from run_experiment import CLASSES, HERE, WORK, write_csv


def main():
    data = np.load(WORK / "features.npz", allow_pickle=False)
    rows, saved = [], {}
    for key in data.files:
        if not key.endswith("_scores"):
            continue
        name = key[:-7]
        scores = data[key]
        saved[key] = scores
        for ident, label, score in zip(data[f"{name}_ids"], data[f"{name}_labels"], scores, strict=True):
            row = dict(dataset=name, sample_id=str(ident), label=int(label), prediction=int(score.argmax()))
            row.update({f"score_{class_name}": int(value) for class_name, value in zip(CLASSES, score, strict=True)})
            rows.append(row)
    np.savez_compressed(HERE / "integer_scores.npz", **saved)
    write_csv(HERE / "generic_per_sample.csv", rows)
    print(f"exported {len(rows)} rows with ten INT8 scores each")


if __name__ == "__main__":
    main()
