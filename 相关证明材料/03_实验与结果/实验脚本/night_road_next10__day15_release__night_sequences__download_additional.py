#!/usr/bin/env python3
"""Download additional NAT2021 road candidates from the fixed AirScape revision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
DAY14 = WORKSPACE / "03_开发复现/第14天航拍样本_20261208"
OUT = HERE / "raw_videos"
REVISION = "a2faf5f4326baa2968a6e6992aa65166b1c59479"
CLIPS = [
    "01024_NAT2021_test_N02026_0.mp4",
    "01031_NAT2021_test_N02029_0.mp4",
    "01034_NAT2021_test_N02029_3.mp4",
    "01120_NAT2021_test_N03008_0.mp4",
    "01232_NAT2021_test_N04035_2.mp4",
    "01304_NAT2021_test_N07003_1.mp4",
    "01311_NAT2021_test_N08001_1.mp4",
    "01320_NAT2021_test_N08004_3.mp4",
    "01343_NAT2021_test_N08013_2.mp4",
    "01157_NAT2021_test_N04010_2.mp4",
    "01240_NAT2021_test_N04037_1.mp4",
    "01255_NAT2021_test_N04042_0.mp4",
    "01257_NAT2021_test_N04043_0.mp4",
    "01170_NAT2021_test_N04014_0.mp4",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    tree = json.loads((DAY14 / "airscape_test_tree.json").read_text(encoding="utf-8-sig"))
    by_name = {Path(row["path"]).name: row for row in tree}
    descriptions = json.loads((DAY14 / "airscape_nat2021_descriptions.json").read_text(encoding="utf-8-sig"))
    desc = {row["row"]["video_id"]: row["row"]["motion_intention"] for row in descriptions}
    OUT.mkdir(parents=True, exist_ok=True)
    receipts = []
    for name in CLIPS:
        row = by_name[name]
        target = OUT / name
        url = f"https://hf-mirror.com/datasets/flora67/AirScape-Dataset/resolve/{REVISION}/test/{name}"
        expected_size = row["size"]
        expected_sha = row["lfs"]["oid"]
        if not target.exists() or target.stat().st_size != expected_size or sha256(target) != expected_sha:
            for attempt in range(4):
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as output:
                        while block := response.read(1024 * 1024):
                            output.write(block)
                    if target.stat().st_size != expected_size or sha256(target) != expected_sha:
                        raise RuntimeError("size or SHA-256 mismatch")
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 * (attempt + 1))
        receipts.append({"clip": name, "local_video": str(target), "url": url, "bytes": expected_size,
                         "sha256": expected_sha, "sha256_match": True, "mirror_revision": REVISION,
                         "description": desc.get(name, ""), "description_is_truth": False})
        print(f"verified {name}", flush=True)
    (HERE / "additional_download_receipts.json").write_text(
        json.dumps(receipts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
