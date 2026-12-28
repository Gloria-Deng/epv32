from __future__ import annotations

import argparse
import io
import json
import os
import struct
import subprocess
import urllib.request
import zlib
from pathlib import Path

EOCD = b"PK\x05\x06"
CDH = b"PK\x01\x02"


class RemoteZip:
    def __init__(self, url: str):
        self.url = url

    def read_at(self, start: int, length: int) -> bytes:
        result = subprocess.run(
            ["curl.exe", "-sS", "--fail", "--retry", "3", "--retry-all-errors", "--max-time", "180", "-H", f"Range: bytes={start}-{start + length - 1}", self.url],
            capture_output=True,
            check=True,
        )
        data = result.stdout
        if len(data) != length:
            raise RuntimeError(f"Short curl Range read: {len(data)} != {length}")
        return data

    def size(self) -> int:
        result = subprocess.run(
            ["curl.exe", "-sS", "--fail", "--max-time", "120", "-H", "Range: bytes=0-0", "-D", "-", "-o", "NUL", self.url],
            capture_output=True,
            check=True,
        )
        headers = result.stdout.decode("latin1")
        for line in headers.splitlines():
            if line.lower().startswith("content-range:") and "/" in line:
                return int(line.rsplit("/", 1)[1])
        raise RuntimeError("Missing Content-Range")

    def central_directory(self) -> list[dict]:
        size = self.size()
        tail = self.read_at(max(0, size - 131072), min(131072, size))
        index = tail.rfind(EOCD)
        if index < 0:
            raise RuntimeError("EOCD not found")
        fields = struct.unpack_from("<4s4H2LH", tail, index)
        cd_size, cd_offset = fields[5], fields[6]
        if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
            zip64_index = tail.rfind(b"PK\x06\x06", 0, index)
            if zip64_index < 0:
                raise RuntimeError("ZIP64 end record not found")
            record = tail[zip64_index:zip64_index + 56]
            _, _, _, _, _, _, _, _, cd_size, cd_offset = struct.unpack_from("<4sQ2H2L4Q", record)
        data = self.read_at(cd_offset, cd_size)
        entries = []
        offset = 0
        while offset < len(data):
            index = data.find(CDH, offset)
            if index < 0:
                break
            fields = struct.unpack_from("<4s6H3L5H2L", data, index)
            method = fields[4]
            compressed_size = fields[8]
            name_length, extra_length, comment_length = fields[10:13]
            local_offset = fields[16]
            name = data[index + 46:index + 46 + name_length].decode("utf-8")
            entries.append({
                "name": name,
                "method": method,
                "compressed_size": compressed_size,
                "local_offset": local_offset,
            })
            offset = index + 46 + name_length + extra_length + comment_length
        return entries

    def extract(self, entry: dict) -> bytes:
        header = self.read_at(entry["local_offset"], 30)
        if header[:4] != b"PK\x03\x04":
            raise RuntimeError("Invalid local file header")
        fields = struct.unpack_from("<4s5H3L2H", header)
        name_length, extra_length = fields[9:11]
        data_offset = entry["local_offset"] + 30 + name_length + extra_length
        data = self.read_at(data_offset, entry["compressed_size"])
        if entry["method"] == 0:
            return data
        if entry["method"] == 8:
            return zlib.decompress(data, -15)
        raise RuntimeError(f"Unsupported compression {entry['method']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://dl.yf.io/bdd100k/mot20/images20-track-val-1.zip")
    parser.add_argument("--index-out", type=Path, required=True)
    args = parser.parse_args()
    remote = RemoteZip(args.url)
    entries = remote.central_directory()
    args.index_out.write_text(json.dumps({"url": args.url, "size": remote.size(), "entries": entries}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"url": args.url, "entries": len(entries), "first": entries[:3], "last": entries[-3:]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
