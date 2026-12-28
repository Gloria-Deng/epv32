"""Convert the CIFARNet held-out split to ordinary 32-pixel EPV32 inputs."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images
from eval_cifar_board import image_features
from eval_cifar_flip import CLASSES, array_batches
from prepare_cifar_shift import matches_source, normalize, small_rgb, write_rows


def read_pictures(source):
    file = pq.ParquetFile(source)
    classes = json.loads(file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    if tuple(classes) != CLASSES:
        raise ValueError("CIFARNet class order differs from the hardware classifier")
    pictures, labels = [], []
    for batch in file.iter_batches(batch_size=256, columns=["img", "label"]):
        for row in batch.to_pylist():
            encoded = row["img"]["bytes"]
            with Image.open(BytesIO(encoded)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                square = ImageOps.fit(rgb, (32, 32), method=Image.Resampling.LANCZOS)
                pictures.append(np.asarray(square))
            labels.append(row["label"])
            if len(labels) % 97 == 1:
                pixels, _ = next(array_batches(pictures[-1][None], np.array(labels[-1:]), None, 12))
                np.testing.assert_array_equal(pixels[0], image_features(BytesIO(encoded), 12))
    return np.stack(pictures), np.asarray(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pictures, labels = read_pictures(args.parquet)
    previous = []
    for path in args.against:
        inputs, _ = raw_images(path)
        previous.append(small_rgb(inputs.transpose(0, 2, 3, 1)))
    compared = np.concatenate(previous)
    with threadpool_limits(limits=4, user_api="blas"):
        rejected = matches_source(small_rgb(pictures), normalize(compared), normalize(compared[:, :, ::-1]))
    unique, rows = set(), []
    for index, rgb in enumerate(pictures):
        if rejected[index] or rgb.tobytes() in unique:
            continue
        unique.add(rgb.tobytes())
        rows.append(index)
    np.savez_compressed(args.out/"cifarnet.npz", images=pictures[rows], labels=labels[rows],
                        ids=np.asarray(rows))
    write_rows(args.out/"cifarnet_rows.csv", ("source_row", "label"), ((i, int(labels[i])) for i in rows))
    print(f"{len(rows)} of {len(labels)} images retained; {np.bincount(labels[rows]).tolist()} by class")


if __name__ == "__main__":
    main()
