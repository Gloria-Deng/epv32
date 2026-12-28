"""Build the 58 BDD100K night-road no-vehicle-label candidates and fetch their JPEGs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

IMAGE_ZIP = "http://128.32.162.150/bdd100k/bdd100k_images_100k.zip"
LABEL_ZIP = "http://128.32.162.150/bdd100k/bdd100k_labels.zip"


class RemoteReader(io.RawIOBase):
    """Seekable ZIP reader with a small block cache for HTTP Range requests."""

    block_size = 1024 * 1024

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.blocks = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def _block(self, index):
        if index not in self.blocks:
            start = index * self.block_size
            end = min(self.size, start + self.block_size) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise RuntimeError(f"Range request returned {response.status}")
                data = response.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"Short range: {len(data)} != {end - start + 1}")
            if len(self.blocks) >= 8:
                self.blocks.pop(next(iter(self.blocks)))
            self.blocks[index] = data
        return self.blocks[index]

    def read(self, count=-1):
        count = self.size - self.pos if count < 0 else min(count, self.size - self.pos)
        if count <= 0:
            return b""
        parts = []
        remaining = count
        while remaining:
            index, offset = divmod(self.pos, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            parts.append(block[offset:offset + take])
            self.pos += take
            remaining -= take
        return b"".join(parts)


def load_candidates(labels_zip, photos):
    vehicles = {"car", "truck", "bus", "train", "motor", "bike"}
    candidates = []
    with ZipFile(labels_zip) as archive:
        names = sorted(name for name in archive.namelist()
                       if name.startswith("100k/val/") and name.endswith(".json"))
        for name in names:
            info = json.loads(archive.read(name))
            attributes = info["attributes"]
            if attributes["timeofday"] != "night" or attributes["scene"] not in {"city street", "highway", "residential"}:
                continue
            objects = info["frames"][0]["objects"]
            relevant = [item for item in objects if item["category"] in vehicles]
            if relevant:
                continue
            photo = Path(name).with_suffix(".jpg").name
            candidates.append({
                "photo": photo, "group": photo.split("-")[0], "scene": attributes["scene"],
                "timeofday": attributes["timeofday"], "width": "", "height": "",
                "source_object_count": len(objects), "source_vehicle_count": 0,
                "review_status": "pending", "image_path": (photos / photo).as_posix(),
            })
    return candidates


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("E:/codexproject/night_independent_20261207"))
    parser.add_argument("--labels-zip", type=Path, default=Path("E:/codexproject/night_independent_20261207/bdd100k_labels.zip"))
    parser.add_argument("--photos", type=Path, default=Path("E:/codexproject/night_independent_20261207/bdd_images"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.photos.mkdir(parents=True, exist_ok=True)
    if not args.labels_zip.is_file():
        urllib.request.urlretrieve(LABEL_ZIP, args.labels_zip)
    candidates = load_candidates(args.labels_zip, args.photos)
    print(f"Night road candidates: {len(candidates)}", flush=True)
    if args.expected_count is not None and len(candidates) != args.expected_count:
        raise RuntimeError(f"Expected {args.expected_count} candidates, got {len(candidates)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, candidates)
    with urllib.request.urlopen(urllib.request.Request(IMAGE_ZIP, method="HEAD"), timeout=60) as response:
        size = int(response.headers["Content-Length"])
    with ZipFile(RemoteReader(IMAGE_ZIP, size)) as archive:
        for index, row in enumerate(candidates, 1):
            target = args.photos / row["photo"]
            if not target.is_file():
                temporary = args.photos / "all" / "100k" / "val" / row["photo"]
                archive.extract(f"100k/val/{row['photo']}", args.photos / "all")
                temporary.replace(target)
            with Image.open(target) as image:
                row["width"], row["height"] = image.size
            row["bytes"] = target.stat().st_size
            row["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            print(f"{index}/{len(candidates)} {row['photo']}", flush=True)
    write_csv(args.out, candidates)
    print("Downloaded all candidates", flush=True)


if __name__ == "__main__":
    main()
