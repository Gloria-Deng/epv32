"""Select small vehicles from BDD100K video groups unused by earlier work."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import fsspec
import numpy as np


STUDY = Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0, str(STUDY))
from prepare_locator import OFFICIAL_IMAGES, load_csv, save_csv
from prepare_bdd import picture_prefix


ROAD_VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}
LABELS = {"car": 1, "truck": 9}


def primary(info):
    width, height = (info["metadata"][name] for name in ("width", "height"))
    side = min(width, height)
    left, top = (width-side)/2, (height-side)/2
    ranked = []
    for item in info["detections"]["detections"]:
        label = item["label"]
        if label not in ROAD_VEHICLES:
            continue
        x, y, w, h = item["bounding_box"]
        x, y, w, h = x*width, y*height, w*width, h*height
        visible_w = max(0., min(x+w, left+side)-max(x,left))
        visible_h = max(0., min(y+h, top+side)-max(y,top))
        ranked.append((visible_w*visible_h, w*h, label, item["occluded"] or item["truncated"]))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    visible, full, label, interrupted = ranked[0]
    area = visible/(side*side)
    if label not in LABELS or interrupted or not .004 <= area <= .065 or visible < .78*full:
        return None
    if any(other != label and size > .55*visible for size, _, other, _ in ranked[1:]):
        return None
    return LABELS[label], area


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-meta", type=Path, required=True)
    parser.add_argument("--prior-partitions", type=Path, required=True)
    parser.add_argument("--older-photos", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    used = {row["group"] for row in load_csv(args.prior_partitions)}
    used.update(row["segment"] for row in load_csv(args.older_photos))
    entries = defaultdict(list)
    for item in json.loads(args.source_meta.read_bytes())["samples"]:
        photo = Path(item["filepath"]).name
        group = picture_prefix(photo)
        if group in used or item["scene"]["label"] not in ("city street", "highway", "residential"):
            continue
        target = primary(item)
        if target is not None:
            kind, area = target
            entries[kind].append(dict(photo=photo, group=group, label=kind, area=area,
                                      scene=item["scene"]["label"], time=item["timeofday"]["label"]))
    print("Eligible fresh photos", {label:len(rows) for label,rows in entries.items()}, flush=True)
    rows = []
    rng = np.random.default_rng(20261430)
    for kind in (9, 1):
        for index in rng.permutation(len(entries[kind])):
            row = entries[kind][index]
            if row["group"] not in used:
                rows.append(row)
                used.add(row["group"])
            if sum(item["label"]==kind for item in rows) == 80:
                break
    args.photos.mkdir(parents=True, exist_ok=True)
    print("Selected fresh photos", dict(Counter(row["label"] for row in rows)), flush=True)
    with fsspec.open(OFFICIAL_IMAGES, block_size=65536, client_kwargs={"trust_env": True}) as remote:
        with ZipFile(remote) as source:
            for row in rows:
                local = args.photos/row["photo"]
                if not local.is_file():
                    local.write_bytes(source.read(f"100k/val/{row['photo']}"))
                row["local_photo"] = local.as_posix()
    save_csv(args.out,rows)
    print("Ready", len(rows), "photos outside the earlier BDD100K groups", flush=True)


if __name__ == "__main__":
    main()
