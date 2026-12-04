"""Export the original CIFAR-10 images for the samples embedded in the FPGA."""

import argparse
import io
import json
from pathlib import Path
import pickle
import re
import tarfile

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLASSES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")


def read_array(header, name):
    text = re.search(rf"\b{name}\[\d+\]\s*=\s*\{{([^}}]+)\}}", header).group(1)
    return np.fromstring(text.strip().rstrip(","), dtype=np.int16, sep=",")


def read_images(path, count):
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet

        batch = next(parquet.ParquetFile(path).iter_batches(batch_size=count, columns=["img", "label"]))
        images = []
        for item in batch.column("img").to_pylist():
            with Image.open(io.BytesIO(item["bytes"])) as image:
                images.append(np.array(image.convert("RGB")).transpose(2, 0, 1))
        return np.stack(images), batch.column("label").to_pylist()

    with tarfile.open(path, "r:gz") as archive:
        with archive.extractfile("cifar-10-batches-py/test_batch") as stream:
            batch = pickle.load(stream, encoding="bytes")
    return batch[b"data"][:count].reshape(count, 3, 32, 32), batch[b"labels"][:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official Python archive or the UofT CIFAR-10 test parquet")
    args = parser.parse_args()

    header = (ROOT / "sw/bench/cifar_int8.h").read_text(encoding="utf-8")
    expected_labels = read_array(header, "cif_lbl")
    expected_pixels = read_array(header, "cif_img")
    count = len(expected_labels)
    images, labels = read_images(args.archive, count)

    report = json.loads((ROOT / "results/bench/cifar10_int8.json").read_text(encoding="utf-8"))
    downsampled = images.reshape(count, 3, 8, 4, 8, 4).mean(axis=(3, 5))
    scaled = (downsampled / 127.5 - 1.0) / report["scales"]["inp"]
    padded = np.zeros((count, 8, 8, 16), dtype=np.int16)
    padded[..., :3] = np.clip(np.rint(scaled), -127, 127).transpose(0, 2, 3, 1)
    if not np.array_equal(labels, expected_labels) or not np.array_equal(padded.ravel(), expected_pixels):
        raise ValueError("The source images do not match the samples in the current EPV32 firmware.")

    target = HERE / "static/samples"
    target.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        Image.fromarray(image.transpose(1, 2, 0)).save(target / f"{index:02d}.png", optimize=True)
    metadata = {
        "classes": CLASSES,
        "samples": [{"index": index, "label": int(label), "image": f"/static/samples/{index:02d}.png"}
                    for index, label in enumerate(labels)],
    }
    (target / "index.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {count} original images. All labels and {padded.size} firmware values match.")


if __name__ == "__main__":
    main()
