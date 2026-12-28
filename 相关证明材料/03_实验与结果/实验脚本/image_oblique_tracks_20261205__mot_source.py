"""Read labelled camera sequences from the official VisDrone MOT archives."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageOps
import requests


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_object_background_20261205"))
from prepare_songdo import RemoteZip, jpeg_entry
from prepare_aerial import write


URL = "https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/main"
SIZES = {"test-dev": 2293482321, "val": 1602397759, "train": 8080572990}


def fetch(first, length, split="test-dev"):
    size = SIZES[split]
    end = min(first + length, size) - 1
    file = f"{URL}/VisDrone2019-MOT-{split}.zip"
    for attempt in range(4):
        try:
            with requests.get(f"{file}?download=true&start={first}&end={end}", headers={"Range": f"bytes={first}-{end}"},
                              timeout=30, stream=True) as result:
                result.raise_for_status()
                if result.headers.get("Content-Range") != f"bytes {first}-{end}/{size}":
                    raise OSError("The VisDrone mirror did not return the requested archive range")
                return result.content
        except OSError:
            if attempt == 3:
                raise


def inventory(work, split="test-dev", cameras=None):
    records, entries = {}, {}
    work.mkdir(parents=True, exist_ok=True)
    source = partial(fetch, split=split)
    with ZipFile(RemoteZip(SIZES[split], source)) as archive:
        notes = {PurePosixPath(name).stem: archive.getinfo(name) for name in archive.namelist()
                 if "/annotations/" in name and name.endswith(".txt")}
        for group, entry in sorted(notes.items()):
            if cameras is not None and group not in cameras:
                continue
            path = work / f"{group}.txt"
            if not path.is_file():
                path.write_bytes(jpeg_entry(entry, source))
            frames = defaultdict(list)
            for row in path.read_text(encoding="ascii").splitlines():
                frame, track, x, y, w, h, scored, kind, truncated, occluded = map(int, row.split(",")[:10])
                if scored and kind in (4, 5, 6, 9) and truncated <= 1 and occluded <= 1:
                    frames[frame].append((track, {4: 1, 5: 5, 6: 9, 9: 7}[kind], x, y, w, h))
            records[group] = frames
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.suffix.lower() == ".jpg" and path.parent.name in records:
                entries[path.parent.name, int(path.stem)] = entry
    return records, entries


def save_photos(entries, folder, keys, split="test-dev"):
    paths = {(group, number): folder / f"{group}_{number:07}.jpg" for group, number in keys}
    pending = sorted(((entries[key], path) for key, path in paths.items() if not path.is_file()),
                     key=lambda record: record[0].header_offset)
    batches = []
    start = stop = 0
    for entry, path in pending:
        first, last = entry.header_offset, entry.header_offset + entry.compress_size + 512
        if not batches or first - stop > 1_500_000 or last - start > 5_000_000:
            batches.append([])
            start = first
        stop = last
        batches[-1].append((entry, path))

    def download(batch):
        first = batch[0][0].header_offset
        last = batch[-1][0]
        data = fetch(first, last.header_offset + last.compress_size + 512 - first, split)
        for entry, path in batch:
            path.write_bytes(jpeg_entry(entry, lambda offset, size: data[offset - first:offset - first + size]))

    with ThreadPoolExecutor(max_workers=5) as workers:
        for _ in workers.map(download, batches):
            pass
    return paths


def overview(work, records, entries, split="test-dev"):
    folder = work / "photos"
    folder.mkdir(exist_ok=True)
    rows = []
    for group, frames in records.items():
        available = sorted(number for number in frames if (group, number) in entries)
        if not available:
            continue
        trucks = [number for number in available if any(record[1] == 9 for record in frames[number])]
        representative = trucks or available
        shapes = Counter({category: len({r[0] for n in available for r in frames[n] if r[1] == category})
                          for category in (1, 9)})
        rows.append(dict(camera=group, frame=representative[len(representative) // 2],
                         cars=shapes[1], trucks=shapes[9]))
    keys = [(row["camera"], row["frame"]) for row in rows]
    photos = save_photos(entries, folder, keys, split)
    paths = [photos[key] for key in keys]
    sheet = Image.new("RGB", (1000, 145 * ((len(paths) + 4) // 5)), "#ededed")
    draw = ImageDraw.Draw(sheet)
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        x, y = i % 5 * 200, i // 5 * 145
        with Image.open(path) as photo:
            row["width"], row["height"] = photo.size
            sheet.paste(ImageOps.contain(photo, (198, 119)), (x, y))
        draw.text((x + 1, y + 119), f'{row["camera"]}  {row["cars"]} car, {row["trucks"]} truck', fill="black")
    sheet.save(work / "camera_samples.jpg")
    write(work / "camera_samples.csv", rows)
    print(len(rows), "camera sequences; annotated examples written", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--split", choices=SIZES, default="test-dev")
    args = parser.parse_args()
    overview(args.work, *inventory(args.work / "annotations", args.split), args.split)
