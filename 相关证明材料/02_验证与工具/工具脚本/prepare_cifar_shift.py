"""Split the labelled CIFAR-10.2 train file and prepare a separate CINIC-10 check."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import defaultdict
import csv
import heapq
from io import BytesIO
from pathlib import Path, PurePosixPath
import random
import re
import tarfile

import numpy as np
from PIL import Image

from diagnose_cifar_transfer import raw_images
from eval_cifar_flip import CLASSES


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def split_cifar(args):
    with np.load(args.test) as test, np.load(args.training) as train:
        held = set(test["ti_indices"].tolist())
        held_images = {row.tobytes() for row in test["images"]}
        images, labels, source = (train[key] for key in ("images", "labels", "ti_indices"))
    seen = set(held_images)
    allowed = []
    for i, (image, source_id) in enumerate(zip(images, source, strict=True)):
        data = image.tobytes()
        if source_id not in held and data not in seen:
            allowed.append(i)
            seen.add(data)
    allowed = np.asarray(allowed)
    generator = np.random.default_rng(20261291)
    train_ids, dev_ids = [], []
    for label in range(len(CLASSES)):
        items = generator.permutation(allowed[labels[allowed] == label])
        dev_count = len(items)//5
        train_ids.extend(items[dev_count:])
        dev_ids.extend(items[:dev_count])
    partitions = {"train": train_ids, "dev": dev_ids}
    for name, ids in partitions.items():
        np.savez_compressed(args.out / f"cifar102_split_{name}.npz",
                            images=images[ids], labels=labels[ids], ids=source[ids])
    write_rows(args.out / "cifar102_partitions.csv", ("purpose", "source_id", "label"),
               ((name, int(source[i]), int(labels[i])) for name, ids in partitions.items() for i in ids))
    print("Original", len(labels), "train", len(train_ids), "dev", len(dev_ids),
          "excluded", len(labels)-len(allowed), flush=True)


def cinic_archive_rows(archive, split):
    seen_split = False
    partition = "valid" if split == "validation" else split
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            parts = PurePosixPath(member.name.removeprefix("./")).parts
            if seen_split and parts and parts[0] in ("train", "valid", "test") and parts[0] != partition:
                break
            if (len(parts) != 3 or parts[0] != partition or parts[1] not in CLASSES
                    or not re.fullmatch(r"n\d+[_-]\d+\.png", parts[2]) or not member.isfile()):
                continue
            seen_split = True
            with source.extractfile(member) as stream:
                yield parts[1], "/".join(parts), stream.read()


def cinic_parquet_rows(path, split):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image", "label"]):
        for row in batch.to_pylist():
            file = row["image"]
            name = PurePosixPath(file["path"]).name
            if re.fullmatch(r"n\d+[_-]\d+\.png", name):
                label = CLASSES[row["label"]]
                partition = "valid" if split == "validation" else split
                yield label, f"{partition}/{label}/{name}", file["bytes"]


def cinic_samples(source, max_per_class):
    rng = random.Random(20261292)
    heaps = defaultdict(list)
    for label, name, data in source:
        rank = rng.random()
        heap = heaps[label]
        item = rank, name, data
        if len(heap) < max_per_class:
            heapq.heappush(heap, item)
        elif rank > heap[0][0]:
            heapq.heapreplace(heap, item)
    return {name: sorted(heap, reverse=True) for name, heap in heaps.items()}


def small_rgb(images):
    return images.reshape(-1, 8, 4, 8, 4, 3).mean((2, 4), dtype=np.float32)


def normalize(views):
    vectors = views.reshape(len(views), -1).copy()
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors /= np.maximum(1, np.linalg.norm(vectors, axis=1, keepdims=True))
    return vectors


def matches_source(images, source, inverted):
    vectors = normalize(images)
    flags = []
    for start in range(0, len(vectors), 64):
        trial = vectors[start:start+64]
        flags.extend((np.maximum((trial @ source.T).max(axis=1), (trial @ inverted.T).max(axis=1)) >= .995).tolist())
    return np.asarray(flags)


def prepare_cinic(args):
    rows = cinic_archive_rows(args.archive, args.split) if args.archive else cinic_parquet_rows(args.parquet, args.split)
    sampled = cinic_samples(rows, args.per_class * 3)
    small = []
    for path in args.against:
        images, _ = raw_images(path)
        small.append(small_rgb(np.asarray(images).transpose(0, 2, 3, 1)))
    originals = np.concatenate(small)
    source = normalize(originals)
    inverted = normalize(originals[:, :, ::-1, :])
    seen = set()
    for manifest in args.exclude_manifest:
        with manifest.open(encoding="utf-8", newline="") as file:
            seen.update(row["imagenet_id"] for row in csv.DictReader(file))
    images, notes = [], []
    if args.unique_within:
        accepted_views = np.empty((len(CLASSES) * args.per_class * 2, source.shape[1]), source.dtype)
    for label, name in enumerate(CLASSES):
        entries = sampled[name]
        source_images = np.stack([np.asarray(Image.open(BytesIO(item[2])).convert("RGB")) for item in entries])
        reduced = small_rgb(source_images)
        hit = matches_source(reduced, source, inverted)
        if args.unique_within:
            direct, reverse = normalize(reduced), normalize(reduced[:, :, ::-1, :])
        accepted = 0
        for index, (item, image, duplicate) in enumerate(zip(entries, source_images, hit, strict=True)):
            identity = PurePosixPath(item[1]).stem
            if duplicate or identity in seen:
                continue
            if args.unique_within:
                pos = 2 * len(images)
                if pos and (accepted_views[:pos] @ direct[index]).max() >= .995:
                    continue
                accepted_views[pos:pos+2] = direct[index], reverse[index]
            seen.add(identity)
            images.append(image)
            notes.append((item[1], identity, label))
            accepted += 1
            if accepted == args.per_class:
                break
        print(name, "accepted", accepted, "similar", int(hit.sum()), flush=True)
    np.savez_compressed(args.out / "cinic_imagenet_test.npz", images=np.stack(images),
                        labels=np.asarray([row[2] for row in notes]), ids=np.asarray([row[1] for row in notes]))
    write_rows(args.out / "cinic_imagenet_manifest.csv", ("archive_member", "imagenet_id", "label"), notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    split = commands.add_parser("cifar102")
    split.add_argument("--training", type=Path, required=True)
    split.add_argument("--test", type=Path, required=True)
    cinic = commands.add_parser("cinic")
    cinic_input = cinic.add_mutually_exclusive_group(required=True)
    cinic_input.add_argument("--archive", type=Path)
    cinic_input.add_argument("--parquet", type=Path)
    cinic.add_argument("--split", choices=("test", "validation", "train"), default="test")
    cinic.add_argument("--exclude-manifest", type=Path, nargs="*", default=[])
    cinic.add_argument("--against", type=Path, nargs="+", required=True)
    cinic.add_argument("--unique-within", action="store_true",
                       help="Reject repeated views including reflections within the new sample as well")
    cinic.add_argument("--per-class", type=int, default=128)
    for mode in (split, cinic):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (split_cifar if args.mode == "cifar102" else prepare_cinic)(args)


if __name__ == "__main__":
    main()
