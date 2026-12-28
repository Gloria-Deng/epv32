"""Prepare balanced cat and dog photos from the official Oxford-IIIT Pet test IDs."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import random
import tarfile

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from diagnose_cifar_transfer import raw_images
from eval_cifar_board import image_features
from eval_cifar_flip import array_batches
from prepare_cifar_shift import matches_source, normalize, small_rgb, write_rows


def annotations(path):
    with tarfile.open(path, "r:gz") as file:
        member = next(m for m in file if m.name.endswith("/test.txt"))
        with file.extractfile(member) as records:
            rows = [line.decode().split() for line in records if line.strip()]
    return {name: (int(breed), int(species)) for name, breed, species, _ in rows}


def gather(args, official):
    groups = defaultdict(list)
    rng = random.Random(20261298)
    for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            name = row["image_id"]
            breed, species = official[name]
            if species-1 != row["label_cat_dog"]:
                raise ValueError(f"Oxford species differs for {name}")
            encoded = row["image"]["bytes"]
            item = rng.random(), name, encoded
            groups[species, breed].append(item)
    return groups


def photo(data):
    with Image.open(BytesIO(data)) as rgb:
        return np.asarray(ImageOps.fit(rgb.convert("RGB"), (32, 32), method=Image.Resampling.LANCZOS))


def select(args, groups):
    reference = []
    for path in args.against:
        pictures, _ = raw_images(path)
        reference.append(small_rgb(pictures.transpose(0, 2, 3, 1)))
    examples = np.concatenate(reference)
    source, mirrored = normalize(examples), normalize(examples[:, :, ::-1, :])
    manifest, chosen = [], []
    for species, target in ((1, 3), (2, 5)):
        breeds = [breed for kind, breed in sorted(groups) if kind == species]
        each, remainder = divmod(args.per_species, len(breeds))
        for i, breed in enumerate(breeds):
            count = each + (i < remainder)
            candidates = sorted(groups[species, breed], reverse=True)[:count*2]
            images = np.stack([photo(item[2]) for item in candidates])
            near = matches_source(small_rgb(images), source, mirrored)
            accepted = 0
            for (_, name, encoded), image, duplicate in zip(candidates, images, near, strict=True):
                if duplicate:
                    continue
                expected, _ = next(array_batches(image[None], np.asarray([target]), None, 12))
                np.testing.assert_array_equal(expected[0], image_features(BytesIO(encoded), size=12))
                manifest.append((name, species, breed, target))
                chosen.append(image)
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise ValueError(f"Only {accepted} of {count} eligible photos in Oxford breed {breed}")
    return np.stack(chosen), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--per-species", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    images, records = select(args, gather(args, annotations(args.annotations)))
    np.savez_compressed(args.out/"oxford_pets.npz", images=images,
                        labels=np.asarray([row[-1] for row in records]),
                        ids=np.asarray([row[0] for row in records]))
    write_rows(args.out/"oxford_manifest.csv", ("image_id", "species", "breed", "label"), records)
    print(f"{len(images)} Oxford test images, {len(images)*432} input bytes match the ordinary upload path")


if __name__ == "__main__":
    main()
