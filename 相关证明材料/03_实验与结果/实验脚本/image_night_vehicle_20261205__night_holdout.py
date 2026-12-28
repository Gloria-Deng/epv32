"""Hold out night vehicle recordings and pair day photographs with darker exposures."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_oblique_vehicle_20261205"),
               str(BENCH / "image_aerial_vehicle_20261205")]
from prepare_aerial import read, write
from prepare_iraq import frames as iraq_frames
from prepare_oblique import normal_box, valid_target, proximity
from prepare_uavdt import annotations, index, original_photo, test_attributes
from shutil import copyfile


IRAQ = {"DJI_0006", "DJI_0007", "DJI_0008", "DJI_0013", "DJI_0014", "DJI_0015",
        "DJI_0016", "DJI_0017", "video_2022-10-07_11-44-22", "video_2022-10-07_11-44-33"}


def item(source, group, frame, track, target, label, photo, box, partition="held"):
    return dict(source=source, group=group, partition=partition, frame=frame, photo=photo,
                track=track, target=target, label=label,
                x=box[0], y=box[1], width=box[2], height=box[3])


def uavdt(root, older, folder):
    photos = folder / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    with ZipFile(root / "uavdt-attributes.zip") as archive:
        groups = {k: v for k, v in test_attributes(archive).items() if v["light"] == "night"}
    annotations_path = root / "uavdt-annotations.zip"
    if not annotations_path.is_file():
        annotations_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip"
    with ZipFile(annotations_path) as archive:
        footage = annotations(archive, groups)
    previous = {(r["group"], int(r["frame"])) for manifest in (
        root / "uavdt/photos.csv", older / "uavdt_test/photos.csv") for r in read(manifest)}
    photos_index = index(root / "uavdt_official_catalog.bin")

    def photo_file(group, number):
        path = photos / f"{group}_{number:06}.jpg"
        if not path.is_file():
            path.write_bytes(original_photo(photos_index[group, number]))
        return path

    native_size = {}
    for group, frames in sorted(footage.items()):
        with Image.open(photo_file(group, min(frames))) as photo:
            native_size[group] = photo.size
    rows = []
    for group, frames in sorted(footage.items()):
        records = defaultdict(list)
        size = native_size[group]
        for number, objects in frames.items():
            if (group, number) not in photos_index or (group, number) in previous:
                continue
            for label, bounds, visible, track in objects:
                if label not in (1, 9) or not visible:
                    continue
                box = normal_box(bounds, size)
                if valid_target(box):
                    records[(label, track)].append((proximity(box), number, box))
        for label in (1, 9):
            ranked = sorted(((max(values), track) for (kind, track), values in records.items() if label == kind),
                            reverse=True)
            for ((_, number, box), track) in ranked[:18 if label == 1 else 60]:
                rows.append(item("UAVDT", group, number, track, "designated", label,
                                 f"{group}_{number:06}.jpg", box))
    keys = sorted({(row["group"], row["frame"]) for row in rows})
    with ThreadPoolExecutor(max_workers=8) as workers:
        for _ in workers.map(lambda key: photo_file(*key), keys):
            continue
    return rows


def iraq(root, folder):
    photos = folder / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    earlier = {row["photo"] for name in ("iraq", "iraq_trucks") for row in read(root / name / "photos.csv")}
    rows = []
    images_path = root / "iraq_vehicle_voc.zip"
    if not images_path.is_file():
        images_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/iraq_vehicle_voc.zip"
    with ZipFile(images_path) as archive:
        for marked in (False, True):
            by_group = defaultdict(list)
            for member, group, number, label, box in iraq_frames(archive, marked):
                name = PurePosixPath(member).name
                if group in IRAQ and name not in earlier and label in (1, 9) and valid_target(box):
                    by_group[group].append((member, group, number, label, box, name))
            for group, candidates in sorted(by_group.items()):
                recent = [row["frame"] for row in rows if row["group"] == group]
                count = Counter(row["label"] for row in rows if row["group"] == group)
                for member, _, number, label, box, name in sorted(candidates, key=lambda row: row[2]):
                    if count[label] >= 14 or any(abs(number - other) < 7 for other in recent):
                        continue
                    rows.append(item("Iraq UAV", group, number, "", "designated" if marked else "primary",
                                     label, name, box))
                    (photos / name).write_bytes(archive.read(member))
                    count[label] += 1
                    recent.append(number)
    return rows


def daylight(previous, folder):
    photos = folder / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    scenes = {"uav0000355_00001_v", "uav0000370_00001_v"}
    rows = []
    for row in read(previous / "tracks/visdrone/order.csv"):
        group = row["group"]
        if group not in scenes or row["mode"] != "marked":
            continue
        marks = previous / "vismot/annotations" / f"{group}.txt"
        native = previous / "vismot/photos" / row["photo"]
        with Image.open(native) as photo:
            size = photo.size
        for record in marks.read_text(encoding="ascii").splitlines():
            number, track, x, y, w, h, *_ = map(int, record.split(",")[:10])
            if (number, track) == (int(row["frame"]), int(row["track"])):
                box = normal_box((x, y, w, h), size)
                rows.append(item("VisDrone daylight", group, number, track, row["target"],
                                 int(row["label"]), row["photo"], box))
                copyfile(native, photos / native.name)
                break
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("original", "previous", "visdrone", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rowsets = (uavdt(args.original, args.previous, args.out),
               iraq(args.original, args.out), daylight(args.visdrone, args.out))
    rows = [row for batch in rowsets for row in batch]
    write(args.out / "photos.csv", rows)
    print(Counter((row["source"], row["label"]) for row in rows), flush=True)


if __name__ == "__main__":
    main()
