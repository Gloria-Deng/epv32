"""Collect four NICO++ classes from the authors' Track 1 archive."""

import argparse
from io import BufferedReader
from pathlib import Path, PurePosixPath
import struct
from zipfile import ZipFile
import zlib

import requests

RELEASE = ("https://www.dropbox.com/scl/fo/ix8u21atdwrstmgjkz2rx/"
           "AP5fheclFPjfbBMbeHoqPow?rlkey=kcbecly7tetqu57v4tsmo095m&dl=1")
TRACK = "track_1/track_1.zip"
LABELS = {"car": 1, "cat": 3, "dog": 5, "truck": 9}
DOMAINS = ("dim", "grass", "outdoor")
HEADER = struct.Struct("<4s5H3I2H")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def destination(name, output):
    path = PurePosixPath(name)
    if len(path.parts) >= 4 and path.parts[-4] == "train" and path.suffix.lower() in IMAGE_TYPES:
        domain, category, filename = path.parts[-3:]
        if domain in DOMAINS and category in LABELS:
            return output / domain / category / filename
    return None


def header(source):
    magic = source.read(4)
    if magic != b"PK\x03\x04":
        return None
    packed = magic + source.read(HEADER.size - 4)
    _, _, flags, method, _, _, check, size, _, name_size, extra_size = HEADER.unpack(packed)
    name = source.read(name_size).decode("utf-8" if flags & 0x800 else "cp437")
    source.read(extra_size)
    return name, flags, method, check, size


def collect_online(output):
    with requests.get(RELEASE, timeout=(20, 110), stream=True) as response:
        response.raise_for_status()
        source = BufferedReader(response.raw, buffer_size=2 * 1024**2)
        while (entry := header(source)) is not None:
            name, flags, method, _, size = entry
            if name == TRACK and method == 0:
                break
            if flags & 8:
                raise ValueError(f"Cannot advance past {name}")
            source.read(size)
        else:
            raise ValueError("Track 1 was absent from the authors' download")
        counts = 0
        transferred = 0
        while (entry := header(source)) is not None:
            name, flags, method, check, size = entry
            if ("train", "water") == PurePosixPath(name).parts[-2:]:
                # The released Track 1 archive lists water after the three selected contexts.
                break
            if flags & 8:
                raise ValueError(f"Missing local member size for {name}")
            raw = source.read(size)
            if len(raw) != size:
                raise ValueError(f"Download ended inside {name}")
            transferred += size
            target = destination(name, output)
            if target is not None:
                if method not in (0, 8):
                    raise ValueError(f"Unsupported image compression in {name}")
                data = zlib.decompress(raw, -15) if method == 8 else raw
                if zlib.crc32(data) != check:
                    raise ValueError(f"Image transfer failed for {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                counts += 1
                if counts % 200 == 0:
                    print(counts, "images", transferred // 1024**2, "MiB transferred", flush=True)
        if transferred == 0:
            raise ValueError("Track 1 did not contain any archive members")
        return counts


def collect_local(archive, output):
    count = 0
    with ZipFile(archive) as source:
        for name in source.namelist():
            target = destination(name, output)
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(name))
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track-zip", type=Path)
    args = parser.parse_args()
    count = collect_local(args.track_zip, args.out) if args.track_zip else collect_online(args.out)
    for domain in DOMAINS:
        print(domain, {label: len(list((args.out / domain / label).glob("*"))) for label in LABELS})
    print(count, "original NICO++ images")


if __name__ == "__main__":
    main()
