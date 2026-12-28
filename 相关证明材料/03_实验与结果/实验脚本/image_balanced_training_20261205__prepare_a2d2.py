"""Select independent A2D2 front-camera photos using the original box labels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import local
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps
import requests

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_road_views_20261205"))
from prepare_road_views import dominant
from road_crop import RESAMPLE
from diagnose_cifar_transfer import table
from prepare_cifar_shift import matches_source, normalize, small_rgb


BUCKET = "https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com"
BOXES = "camera_lidar_semantic_bboxes/"
FRONT = "cam_front_center/"
SIZE = (1920, 1208)
ROAD_VEHICLES = {"Car", "Truck", "VanSUV", "Bus", "Trailer", "UtilityVehicle", "EmergencyVehicle"}
S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CLIENTS = local()


def request(url, params=None):
    if not hasattr(CLIENTS, "session"):
        CLIENTS.session = requests.Session()
    for attempt in range(3):
        try:
            with CLIENTS.session.get(url, params=params, timeout=25) as response:
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def listing(prefix, folders=False):
    params = {"list-type": "2", "prefix": prefix}
    if folders:
        params["delimiter"] = "/"
    keys = []
    while True:
        source = ElementTree.fromstring(request(BUCKET, params=params))
        path = f"{S3}CommonPrefixes/{S3}Prefix" if folders else f"{S3}Contents/{S3}Key"
        keys.extend(item.text for item in source.findall(path))
        next_page = source.findtext(f"{S3}NextContinuationToken")
        if next_page is None:
            return keys
        params["continuation-token"] = next_page


def primary_vehicle(key, cache):
    path = cache/Path(key).name
    if not path.is_file():
        path.write_bytes(request(BUCKET+"/"+quote(key)))
    boxes = json.loads(path.read_bytes())
    objects = []
    for annotation in boxes.values():
        label = annotation["class"]
        if label not in ROAD_VEHICLES:
            continue
        x0, y0, x1, y1 = annotation["2d_bbox"]
        size = (x0, y0, x1-x0, y1-y0)
        qualified = annotation["occlusion"] <= 2 and annotation["truncation"] <= .25
        objects.append((label, size, qualified))
    return dominant(objects, *SIZE)


def look_at_box(key, cache):
    target = primary_vehicle(key, cache)
    if target is None:
        return None
    _, label, coverage = target
    picture = key.replace("/label3D/", "/camera/").replace("_label3D_", "_camera_").removesuffix(".json")+".png"
    number = int(Path(key).stem.split("_")[-1])
    return dict(annotation=key, photo=picture, sequence=key.split("/")[1], frame=number, label=label, area=coverage)


def photo_pixels(row):
    payload = request(BUCKET+"/"+quote(row["photo"]))
    with Image.open(BytesIO(payload)) as image:
        if image.size != SIZE:
            raise ValueError(f"Unexpected A2D2 image size {image.size} in {row['photo']}")
        return np.asarray(ImageOps.fit(image.convert("RGB"), (32, 32), method=RESAMPLE))


def evenly(keys, limit):
    keys = sorted(key for key in keys if key.endswith(".json"))
    indices = np.linspace(0, len(keys)-1, min(limit, len(keys)), dtype=int)
    return [keys[index] for index in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--annotations-per-sequence", type=int, default=112)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out/"boxes"
    cache.mkdir(exist_ok=True)
    scenes = [path for path in listing(BOXES, folders=True) if path.split("/")[1][:4] == "2018"]
    candidates = defaultdict(list)
    with ThreadPoolExecutor(max_workers=22) as pool:
        keys = pool.map(listing, [scene+"label3D/"+FRONT for scene in scenes])
        requested = [key for batch in keys for key in evenly(batch, args.annotations_per_sequence)]
        print("A2D2 annotated frames sampled", len(requested), "sequences", len(scenes), flush=True)
        for row in pool.map(partial(look_at_box, cache=cache), requested):
            if row:
                candidates[row["sequence"], row["label"]].append(row)
        rng = np.random.default_rng(20261383)
        choices = []
        for (scene, label), items in sorted(candidates.items()):
            frames = []
            for index in rng.permutation(len(items)):
                row = items[index]
                if any(abs(previous-row["frame"]) < 50 for previous in frames):
                    continue
                frames.append(row["frame"])
                choices.append(row)
                if len(frames) == 12:
                    break
        print("Qualified before image comparison", Counter(row["label"] for row in choices), flush=True)
        photos, manifest, earlier = [], [], []
        for row, image in zip(choices, pool.map(photo_pixels, choices), strict=True):
            miniature = small_rgb(image[None])
            if earlier:
                previous = np.concatenate(earlier)
                if matches_source(miniature, normalize(previous), normalize(previous[:, :, ::-1]))[0]:
                    continue
            earlier.append(miniature)
            photos.append(image)
            manifest.append(row)
    labels = np.asarray([row["label"] for row in manifest])
    np.savez_compressed(args.out/"a2d2.npz", images=np.stack(photos), labels=labels)
    table(args.out/"a2d2_photos.csv", manifest)
    print("A2D2 retained", len(photos), dict(Counter(labels.tolist())), flush=True)


if __name__ == "__main__":
    main()
