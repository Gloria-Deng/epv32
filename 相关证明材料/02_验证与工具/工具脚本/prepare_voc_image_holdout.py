"""Prepare a balanced, subject-centred classification check from VOC2007 test."""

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
from pathlib import Path, PurePosixPath
import random
import tarfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images
from eval_cifar_board import image_features
from eval_cifar_flip import array_batches
from prepare_cifar_shift import matches_source, normalize, small_rgb, write_rows


LABELS = {"aeroplane": 0, "car": 1, "bird": 2, "cat": 3, "dog": 5, "horse": 7, "boat": 8}


def annotations(archive):
    result = defaultdict(list)
    root = "VOCdevkit/VOC2007/"
    listing = archive.extractfile(root+"ImageSets/Main/test.txt")
    names = sorted(row.decode().strip() for row in listing if row.strip())
    generator = random.Random(20261301)
    for name in names:
        record = ET.parse(archive.extractfile(root+f"Annotations/{name}.xml")).getroot()
        objects = record.findall("object")
        classes = {obj.findtext("name") for obj in objects} & LABELS.keys()
        if len(classes) != 1:
            continue
        target, = classes
        width, height = (int(record.findtext(f"size/{axis}")) for axis in ("width", "height"))
        boxes = []
        for obj in objects:
            if obj.findtext("name") != target or obj.findtext("difficult") != "0":
                continue
            xmin, ymin, xmax, ymax = (int(obj.findtext(f"bndbox/{side}")) for side in ("xmin", "ymin", "xmax", "ymax"))
            area = (xmax-xmin+1)*(ymax-ymin+1)
            if area >= .06*width*height:
                boxes.append((area, (xmin-1, ymin-1, xmax, ymax)))
        if boxes:
            _, box = max(boxes)
            result[target].append((generator.random(), name, box))
    return result


def crop_square(image, box):
    left, top, right, bottom = box
    length = min(max(right-left, bottom-top)*1.1, *image.size)
    x = max(0, min((left+right-length)/2, image.width-length))
    y = max(0, min((top+bottom-length)/2, image.height-length))
    return image.resize((32, 32), Image.Resampling.LANCZOS, box=(x, y, x+length, y+length)), (x, y, length)


def prepare(args, archive):
    pool = annotations(archive)
    pictures = []
    manifest = []
    reference = []
    for path in args.against:
        images, _ = raw_images(path)
        reference.append(small_rgb(images.transpose(0, 2, 3, 1)))
    originals = np.concatenate(reference)
    reference, mirrored = normalize(originals), normalize(originals[:, :, ::-1, :])
    images = {PurePosixPath(member.name).stem: member for member in archive.getmembers()
              if "/JPEGImages/" in member.name and member.name.endswith(".jpg")}
    for name, label in sorted(LABELS.items(), key=lambda item: item[1]):
        views = []
        records = []
        candidates = sorted(pool[name])[:args.per_class*2]
        for _, img_id, box in candidates:
            with Image.open(archive.extractfile(images[img_id])) as picture:
                view, position = crop_square(picture.convert("RGB"), box)
                views.append(view)
                records.append((img_id, name, label, *position))
        resized = np.stack(views)
        duplicate = matches_source(small_rgb(resized), reference, mirrored)
        take = np.flatnonzero(~duplicate)[:args.per_class]
        for i in take:
            stream = BytesIO()
            views[i].save(stream, "PNG")
            stream.seek(0)
            expected, _ = next(array_batches(resized[i:i+1], np.asarray([label]), None, 12))
            np.testing.assert_array_equal(expected[0], image_features(stream, size=12))
            pictures.append(resized[i])
            manifest.append(records[i])
        print(f"{name}: {len(take)} of {len(candidates)} eligible source images", flush=True)
    return np.stack(pictures), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--per-class", type=int, default=120)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive) as archive, threadpool_limits(limits=4, user_api="blas"):
        images, records = prepare(args, archive)
    np.savez_compressed(args.out/"voc2007.npz", images=images, labels=np.asarray([row[2] for row in records]),
                        ids=np.asarray([row[0] for row in records]))
    write_rows(args.out/"voc2007_manifest.csv", ("image_id", "class", "label", "x", "y", "side"), records)


if __name__ == "__main__":
    main()
