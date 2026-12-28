"""Build split-specific pet images with paired original and replacement backgrounds."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def oxford_masks(path):
    with tarfile.open(path, "r:gz") as archive:
        labels = archive.extractfile("annotations/trainval.txt")
        records = {name: (int(breed), int(kind)) for name, breed, kind, _ in
                   (line.split() for line in labels.read().decode().splitlines() if line.strip())}
        masks = {Path(member.name).stem: archive.extractfile(member).read() for member in archive.getmembers()
                 if member.isfile() and member.name.startswith("annotations/trimaps/") and member.name.endswith(".png")
                 and Path(member.name).stem in records}
    return records, masks


def square(data, resampling, rgb=True):
    with Image.open(BytesIO(data)) as image:
        if rgb:
            image = image.convert("RGB")
        return np.array(ImageOps.fit(image, (32, 32), method=resampling))


def split_photos(records, masks, seed):
    rng = np.random.default_rng(seed)
    development = set()
    for kind, breeds_to_dev in ((1, 3), (2, 5)):
        breeds = sorted({breed for breed, k in records.values() if k == kind})
        development.update(rng.permutation(breeds)[:breeds_to_dev])
    names = sorted(records.keys() & masks.keys())
    retained = {}
    for partition, limit in (("training", 720), ("development", 150)):
        for kind in (1, 2):
            accepted = [n for n in names if records[n][1] == kind
                        and ((records[n][0] in development) == (partition == "development"))]
            retained.update((name, partition) for name in rng.permutation(accepted)[:limit])
    return retained


def composed(pixels, masks, rows, seed):
    rng = np.random.default_rng(seed)
    area = [(mask == 1).mean() for mask in masks]
    donor_pool = [i for i, amount in enumerate(area) if .12 <= amount <= .64 and (masks[i] == 2).mean() > .20]
    background = {i: cv2.inpaint(pixels[i], (masks[i] != 2).astype(np.uint8), 3, cv2.INPAINT_TELEA)
                  for i in donor_pool}
    result = []
    for i, mask in enumerate(masks):
        eligible = [j for j in donor_pool if rows[i]["label"] != rows[j]["label"]]
        j = rng.choice(eligible)
        weights = np.choose(np.clip(mask, 1, 3) - 1, (1., 0., .50))[:, :, None]
        replaced = np.rint(pixels[i] * weights + background[j] * (1. - weights)).astype(np.uint8)
        result.append(replaced)
        rows[i]["donor"] = rows[j]["photo"]
        rows[i]["visible_area"] = round(area[i], 5)
    return np.stack(result)


def prepare_oxford(args):
    records, masks = oxford_masks(args.annotations)
    selected = split_photos(records, masks, args.seed)
    buckets = {name: ([], [], []) for name in ("training", "development")}
    for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=64, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            name = row["image_id"]
            partition = selected.get(name)
            if partition is None:
                continue
            breed, species = records[name]
            pixels, matte, metadata = buckets[partition]
            pixels.append(square(row["image"]["bytes"], Image.Resampling.LANCZOS))
            matte.append(square(masks[name], Image.Resampling.NEAREST, rgb=False))
            metadata.append(dict(source="Oxford trainval", photo=name, breed=breed, label={1: 3, 2: 5}[species]))
    for partition, (images, matte, metadata) in buckets.items():
        replacement = composed(images, matte, metadata, args.seed)
        np.savez_compressed(args.out / f"{partition}.npz", images=np.stack(images), replaced=replacement,
                            labels=[row["label"] for row in metadata])
        write_csv(args.out / f"{partition}.csv", metadata)
        print(partition, len(metadata), len({row["breed"] for row in metadata}), flush=True)


def prepare_afhq(args):
    rng = np.random.default_rng(args.seed)
    photos, rows = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        for label, species in ((3, "cat"), (5, "dog")):
            files = sorted(name for name in archive.namelist() if f"/val/{species}/" in "/" + name
                           and Path(name).suffix.lower() in (".jpg", ".jpeg", ".png"))
            for i in rng.permutation(len(files))[:args.per_class]:
                name = files[i]
                photos.append(square(archive.read(name), Image.Resampling.LANCZOS))
                rows.append(dict(source="AFHQ val", photo=name, label=label))
    np.savez_compressed(args.out / "afhq_val.npz", images=np.stack(photos), labels=[row["label"] for row in rows])
    write_csv(args.out / "afhq_val.csv", rows)
    print("AFHQ val", len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    oxford = commands.add_parser("oxford")
    oxford.add_argument("--parquet", required=True, type=Path)
    oxford.add_argument("--annotations", required=True, type=Path)
    afhq = commands.add_parser("afhq")
    afhq.add_argument("--archive", required=True, type=Path)
    afhq.add_argument("--per-class", type=int, default=500)
    for command in (oxford, afhq):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--seed", type=int, default=20261265)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (prepare_oxford if args.source == "oxford" else prepare_afhq)(args)


if __name__ == "__main__":
    main()
