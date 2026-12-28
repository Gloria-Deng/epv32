#!/usr/bin/env python3
"""Register five unused local UAVDT night sequences as an independent aerial group."""
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = Path("E:/codexproject/night_independent_20261207/uavdt_images")
ATTRIBUTES = Path("E:/codexproject/epv32_aerial_vehicle_20261205/uavdt-attributes.zip")
ANNOTATIONS = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip")
PHOTOS = {
    "M0203_000001.jpg": Path("E:/codexproject/epv32_night_vehicle_20261205/cross_camera/photos/M0203_000001.jpg"),
    "M0205_000362.jpg": Path("E:/codexproject/epv32_aerial_vehicle_20261205/uavdt/photos/M0205_000362.jpg"),
    "M0205_000453.jpg": Path("E:/codexproject/epv32_aerial_vehicle_20261205/uavdt/photos/M0205_000453.jpg"),
    "M1001_000001.jpg": Path("E:/codexproject/epv32_night_vehicle_20261205/cross_camera/photos/M1001_000001.jpg"),
    "M1101_000001.jpg": Path("E:/codexproject/epv32_night_vehicle_20261205/cross_camera/photos/M1101_000001.jpg"),
}
LABELS = {1: "car", 2: "truck", 3: "bus"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {}
    with ZipFile(ATTRIBUTES) as archive:
        for name in archive.namelist():
            if "/test/" not in name or not name.endswith("_attr.txt"):
                continue
            group = Path(name).stem.removesuffix("_attr").strip()
            values = tuple(int(value) for value in archive.read(name).decode("ascii").strip().split(","))
            groups[group] = {"camera": "bird" if values[8] else "side" if values[7] else "front",
                             "light": "night" if values[1] else "fog" if values[2] else "day"}
    annotations = {}
    with ZipFile(ANNOTATIONS) as archive:
        for group in {name.split("_")[0] for name in PHOTOS}:
            member = f"UAV-benchmark-MOTD_v1.0/GT/{group}_gt_whole.txt"
            for line in archive.read(member).decode("ascii").splitlines():
                frame, track, x, y, w, h, out, occult, label = map(int, line.split(","))
                if label in LABELS:
                    annotations.setdefault(f"{group}_{frame:06d}.jpg", []).append({
                        "frame": frame, "track": track, "left": x, "top": y, "width": w, "height": h,
                        "out": out, "occult": occult, "category": LABELS[label],
                    })
    images, boxes = [], []
    for photo, source in PHOTOS.items():
        group, frame_text = Path(photo).stem.split("_")
        frame = int(frame_text)
        target = OUT / photo
        if not target.exists():
            shutil.copy2(source, target)
        with Image.open(target) as image:
            width, height = image.size
        items = annotations.get(photo, [])
        counts = Counter(item["category"] for item in items)
        images.append({
            "photo": photo, "sequence": group, "frame": frame, "source": "UAVDT benchmark M test",
            "view": f"aerial_{groups[group]['camera']}", "date": "unknown",
            "camera": f"uavdt_{groups[group]['camera']}",
            "scene": "urban intersection", "timeofday": "night",
            "width": width, "height": height, "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "image_path": target.as_posix(),
            "explicit_car_count": counts["car"], "explicit_truck_count": counts["truck"],
            "other_vehicle_count": counts["bus"], "vehicle_count": len(items),
            "no_vehicle_confirmed": 0, "review_status": "official_annotations",
            "label_source": "UAVDT GT whole", "split_use": "final_eval",
        })
        for item in items:
            boxes.append({"photo": photo, "annotation_id": f"{group}_{frame:06d}_T{item['track']:03d}",
                          "category": item["category"], "left": item["left"], "top": item["top"],
                          "width": item["width"], "height": item["height"], "source": "UAVDT GT whole",
                          "track": item["track"], "out_of_view": item["out"], "occlusion": item["occult"]})
    write_csv(HERE / "uavdt_images.csv", images)
    write_csv(HERE / "uavdt_annotations.csv", boxes)
    print(f"images={len(images)} sequences={len({row['sequence'] for row in images})} boxes={len(boxes)}")
    print(Counter(row["category"] for row in boxes))


if __name__ == "__main__":
    main()
