#!/usr/bin/env python3
"""Download the five Detection 2020-only candidate images from the Kaggle mirror."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
DATASET = "andreaperini/bdd100k"
OUT = Path("E:/codexproject/bdd2020_retry_download/difference_images")


def main():
    with (HERE / "difference_added.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    OUT.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    output = []
    for row in rows:
        photo = row["photo"]
        target = OUT / photo
        if not target.is_file():
            remote = f"100k_images_val/bdd100k/images/100k/val/{photo}"
            api.dataset_download_file(DATASET, remote, path=str(OUT), force=True, quiet=False)
            downloaded = OUT / "100k_images_val" / "bdd100k" / "images" / "100k" / "val" / photo
            if not downloaded.is_file():
                raise RuntimeError(f"Downloaded file not found: {downloaded}")
            downloaded.replace(target)
        with Image.open(target) as image:
            width, height = image.size
        raw = target.read_bytes()
        record = dict(row)
        record.update({
            "image_path": target.as_posix(),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "width": width,
            "height": height,
            "download_url": f"https://www.kaggle.com/datasets/{DATASET}",
            "remote_file": f"100k_images_val/bdd100k/images/100k/val/{photo}",
        })
        output.append(record)
        print(photo, len(raw), hashlib.sha256(raw).hexdigest(), flush=True)
    with (HERE / "difference_images.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (HERE / "difference_images.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
