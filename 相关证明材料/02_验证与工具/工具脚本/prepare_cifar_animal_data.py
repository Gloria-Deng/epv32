"""Prepare a CIFARNet training partition and independent ImageNetV2 inputs."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import tarfile
from io import BytesIO
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images
from prepare_cifar_shift import matches_source, normalize, small_rgb, write_rows


IMAGENET = {
    0: (404, 895),
    1: (436, 511, 609, 627, 656, 751, 817),
    2: tuple(range(7, 25)),
    3: tuple(range(281, 286)),
    5: tuple(range(151, 269)),
    6: (30, 31, 32),
    7: (339,),
    8: (403, 510, 914),
    9: (555, 569, 675, 717, 864, 867),
}


def rgb_square(encoded):
    with Image.open(BytesIO(encoded)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(ImageOps.fit(image, (32, 32), method=Image.Resampling.LANCZOS))


def overlaps(images, sources):
    previous = []
    for path in sources:
        pixels, _ = raw_images(path)
        previous.append(small_rgb(pixels.transpose(0, 2, 3, 1)))
    compressed = np.concatenate(previous)
    return matches_source(small_rgb(images), normalize(compressed), normalize(compressed[:, :, ::-1]))


def novel_indices(images, rejected):
    seen = set()
    clean = []
    for index in np.flatnonzero(~rejected):
        key = images[index].tobytes()
        if key not in seen:
            seen.add(key)
            clean.append(index)
    return np.asarray(clean, dtype=np.intp)


def from_cifarnet(args):
    file = pq.ParquetFile(args.parquet)
    labels = np.asarray(file.read(columns=["label"])["label"])
    generator = np.random.default_rng(1205)
    reserve = (args.train + args.dev) * 5 // 4
    rows = np.sort(np.concatenate([
        generator.choice(np.flatnonzero(labels == cls), reserve, replace=False) for cls in range(10)
    ]))
    output, offset = [], 0
    for batch in file.iter_batches(batch_size=512, columns=["img"]):
        count = batch.num_rows
        positions = rows[np.searchsorted(rows, offset):np.searchsorted(rows, offset+count)] - offset
        output.extend(rgb_square(batch.column(0)[int(i)].as_py()["bytes"]) for i in positions)
        offset += count
    images, y = np.stack(output), labels[rows]
    with threadpool_limits(limits=4, user_api="blas"):
        clean = novel_indices(images, overlaps(images, args.against))
        dev = np.concatenate([generator.permutation(clean[y[clean] == cls])[:args.dev] for cls in range(10)])
        train_pool = clean[~np.isin(clean, dev)]
        ref = small_rgb(images[dev])
        unchanged = train_pool[~matches_source(small_rgb(images[train_pool]), normalize(ref),
                                                normalize(ref[:, :, ::-1]))]
    train = np.concatenate([generator.permutation(unchanged[y[unchanged] == cls])[:args.train] for cls in range(10)])
    notes = []
    for role, indices in (("train", train), ("dev", dev)):
        np.savez_compressed(args.out/f"cifarnet_{role}.npz", images=images[indices], labels=y[indices], ids=rows[indices])
        notes.extend((role, int(rows[i]), int(y[i])) for i in indices)
        print(role, len(indices), np.bincount(y[indices], minlength=10).tolist(), flush=True)
    write_rows(args.out/"cifarnet_partition.csv", ("partition", "source_row", "label"), notes)


def from_imagenet_v2(args):
    mapping = {synset: label for label, synsets in IMAGENET.items() for synset in synsets}
    names, labels, images = [], [], []
    with tarfile.open(args.archive, "r|*") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() not in (".jpeg", ".jpg", ".png"):
                continue
            parent = path.parent.name
            if not parent.isdigit() or int(parent) not in mapping:
                continue
            with archive.extractfile(member) as encoded:
                images.append(rgb_square(encoded.read()))
            labels.append(mapping[int(parent)])
            names.append((int(parent), path.name))
    pictures, y = np.stack(images), np.asarray(labels)
    with threadpool_limits(limits=4, user_api="blas"):
        clean = novel_indices(pictures, overlaps(pictures, args.against))
    rng = np.random.default_rng(1206)

    groups = [rng.permutation(clean[y[clean] == cls])[:args.per_class] for cls in IMAGENET]
    chosen = np.concatenate(groups)
    np.savez_compressed(args.out/"imagenetv2.npz", images=pictures[chosen], labels=y[chosen])
    write_rows(args.out/"imagenetv2_samples.csv", ("class_index", "filename", "label"),
               ((names[i][0], names[i][1], int(y[i])) for i in chosen))
    print(len(chosen), np.bincount(y[chosen], minlength=10).tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cifarnet = commands.add_parser("cifarnet")
    cifarnet.add_argument("--parquet", required=True, type=Path)
    cifarnet.add_argument("--train", type=int, default=960)
    cifarnet.add_argument("--dev", type=int, default=240)
    cifarnet.set_defaults(prepare=from_cifarnet)
    imagenet = commands.add_parser("imagenetv2")
    imagenet.add_argument("--archive", required=True, type=Path)
    imagenet.add_argument("--per-class", type=int, default=180)
    imagenet.set_defaults(prepare=from_imagenet_v2)
    for command in (cifarnet, imagenet):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--against", required=True, nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.prepare(args)


if __name__ == "__main__":
    main()
