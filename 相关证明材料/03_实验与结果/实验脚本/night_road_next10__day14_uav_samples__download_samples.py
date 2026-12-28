#!/usr/bin/env python3
"""Download the selected NAT2021 clips listed in download_manifest.json."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
OUT = WORKSPACE / "03_开发复现/第14天航拍样本_20261208/raw_videos"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(row: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / Path(row["path"]).name
    if not target.exists() or target.stat().st_size != row["size"] or sha256(target) != row["sha256"]:
        for attempt in range(4):
            try:
                request = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                if target.stat().st_size != row["size"] or sha256(target) != row["sha256"]:
                    raise ValueError("size or SHA-256 mismatch")
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
    return {"path": row["path"], "local_video": str(target), "sha256": sha256(target), "verified": True}


def main() -> None:
    rows = json.loads((HERE / "download_manifest.json").read_text(encoding="utf-8-sig"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(download, rows))
    (HERE / "download_receipts.json").write_text(
        json.dumps(receipts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verified {len(receipts)} videos")


if __name__ == "__main__":
    main()
