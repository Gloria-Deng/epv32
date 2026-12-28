#!/usr/bin/env python3
"""Build corrected pixel_training_1p24 classification samples from day-4 full images."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = Path("E:/codexproject/epv32_yolox_night_20261207")
OUT = Path("E:/codexproject/epv32_12x12_night_20261207")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"),
                str(ROOT / "03_实验与结果/results/bench/road333_tight_crop_20261206")]
from run_tight_crop import direct_training_view, read_csv, write_csv


def main():
    rows = read_csv(DATA / "manifest.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "dev"):
        for source in ("mio", "traffic"):
            images, labels, ids, frames, photos = [], [], [], [], []
            for row in rows:
                if row["split"] != split or row["source"] != source:
                    continue
                with Image.open(row["image_path"]) as opened:
                    photo = opened.convert("RGB")
                width, height = photo.size
                with Path(row["label_path"]).open(encoding="utf-8") as stream:
                    for object_index, line in enumerate(stream):
                        class_id, cx, cy, box_width, box_height = line.split()
                        class_id = int(class_id)
                        if class_id not in {0, 7}:
                            continue
                        cx, cy, box_width, box_height = map(float, (cx, cy, box_width, box_height))
                        box = ((cx - box_width / 2) * width, (cy - box_height / 2) * height,
                               box_width * width, box_height * height)
                        view, _ = direct_training_view(photo, box)
                        images.append(view)
                        labels.append(1 if class_id == 0 else 9)
                        ids.append(f"{row['source_frame_id']}_O{object_index:03d}")
                        frames.append(row["source_frame_id"])
                        photos.append(row["photo"])
            path = OUT / f"{source}_{split}.npz"
            np.savez_compressed(path, images=np.asarray(images, dtype=np.uint8),
                                labels=np.asarray(labels, dtype=np.int64), ids=np.asarray(ids, dtype=np.str_),
                                frame_ids=np.asarray(frames, dtype=np.str_), photos=np.asarray(photos, dtype=np.str_))
            counts = Counter(labels)
            summary[f"{source}_{split}"] = dict(path=str(path), samples=len(labels), car=counts[1], truck=counts[9])
            print(f"{source}/{split}: {len(labels)} samples car={counts[1]} truck={counts[9]}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
