#!/usr/bin/env python3
"""Inspect and selectively read the official DroneVehicle-Night ZIP over HTTP Range."""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

DEFAULT_URL = (
    "https://download.scidb.cn/download?"
    "fileId=ebd355692c0b926eadc7e70a112a062e&path=/V2/DroneVehicle-night.zip"
    "&fileName=DroneVehicle-night.zip"
)
EXPECTED_SIZE = 8_325_770_544


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url: str, size: int, block_size: int = 262_144):
        self.url = url
        self.size = size
        self.block_size = block_size
        self.pos = 0
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            new_pos = offset
        elif whence == 1:
            new_pos = self.pos + offset
        elif whence == 2:
            new_pos = self.size + offset
        else:
            raise ValueError("invalid whence")
        if new_pos < 0:
            raise ValueError("negative seek")
        self.pos = new_pos
        return new_pos

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            if response.status != 206:
                raise RuntimeError(f"server ignored Range: HTTP {response.status}")
            data = response.read()
        expected = end - start + 1
        if len(data) != expected:
            raise RuntimeError(f"short Range response: {len(data)} != {expected}")
        return data

    def _block(self, index: int) -> bytes:
        if index not in self._cache:
            start = index * self.block_size
            end = min(start + self.block_size, self.size) - 1
            if len(self._cache) >= 64:
                self._cache.pop(next(iter(self._cache)))
            self._cache[index] = self._fetch(start, end)
        return self._cache[index]

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        chunks = []
        remaining = size
        while remaining:
            index = self.pos // self.block_size
            within = self.pos % self.block_size
            take = min(remaining, len(self._block(index)) - within)
            chunks.append(self._block(index)[within : within + take])
            self.pos += take
            remaining -= take
        return b"".join(chunks)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_remote_zip(url: str = DEFAULT_URL) -> zipfile.ZipFile:
    reader = HTTPRangeReader(url, EXPECTED_SIZE)
    return zipfile.ZipFile(reader, "r")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--show", type=int, default=30, help="number of sample names")
    parser.add_argument("--read", help="read one ZIP member as UTF-8 or bytes info")
    args = parser.parse_args()

    with open_remote_zip(args.url) as archive:
        names = archive.namelist()
        files = [info for info in archive.infolist() if not info.is_dir()]
        suffix_counts = Counter(Path(info.filename).suffix.lower() or "<none>" for info in files)
        roots = Counter(info.filename.split("/", 1)[0] for info in files)
        split_counts = Counter(
            info.filename.split("/")[1] if len(info.filename.split("/")) > 1 else "<root>"
            for info in files
        )
        directory_counts = Counter()
        for depth in (3, 4, 5):
            counter = Counter("/".join(info.filename.split("/")[:depth]) for info in files)
            directory_counts[f"depth_{depth}"] = dict(counter.most_common())
        summary = {
            "url": args.url,
            "expected_size": EXPECTED_SIZE,
            "members": len(names),
            "files": len(files),
            "suffix_counts": dict(suffix_counts.most_common()),
            "roots": dict(roots.most_common()),
            "second_level_counts": dict(split_counts.most_common()),
            "directory_counts": dict(directory_counts),
            "sample_files": [info.filename for info in files[: args.show]],
            "sample_txt": [info.filename for info in files if info.filename.endswith(".txt")][: args.show],
            "compression_types": dict(Counter(info.compress_type for info in files)),
            "total_uncompressed": sum(info.file_size for info in files),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.json_out:
            args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.read:
            info = archive.getinfo(args.read)
            data = archive.read(info)
            print(f"\n--- {args.read} ({len(data)} bytes) ---")
            try:
                print(data.decode("utf-8")[:20000])
            except UnicodeDecodeError:
                print(data[:256].hex())


if __name__ == "__main__":
    main()
