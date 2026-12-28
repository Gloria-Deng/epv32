"""Reserve new camera recordings for positive and negative vehicle replay."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile

from PIL import Image

from prepare_examples import AERIAL_INPUT, REQUESTED_EVIDENCE, VisDroneLocator, normal_box, render, save


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_tracks_20261205"))
from mot_source import inventory, save_photos
from prepare_oblique import proximity, valid_target
from prepare_uavdt import annotations, index, original_photo


def scene_objects(frames, size, eligible):
    tracks, negative = defaultdict(list), {}
    for number, objects in frames.items():
        if number not in eligible:
            continue
        has_truck = int(any(label == 9 for label, *_ in objects))
        slots = []
        for label, rect, visible, track in objects:
            if not visible or label not in (1, 9):
                continue
            box = normal_box(rect, size)
            if not valid_target(box):
                continue
            rank = proximity(box)
            tracks[label, track].append((rank, number, box, has_truck))
            if label == 1 and not has_truck:
                slots.append((rank, track, box))
        if slots:
            _, track, box = max(slots)
            negative[number] = track, box
    return tracks, negative


def recording(source, group, frames, size, eligible):
    tracks, negative = scene_objects(frames, size, eligible)
    rows = []
    for (label, track), examples in sorted(tracks.items()):
        _, number, box, has_truck = max(examples)
        if label == 9 or has_truck:
            rows.append((number, track, label, box, has_truck))
    sequence = sorted(negative)
    spaced = sequence[::max(12, len(sequence) // 20)][:20]
    rows.extend((number, negative[number][0], 1, negative[number][1], 0) for number in spaced)
    return [(dict(source=source, group=group, frame=number, track=track, label=label,
                  target="designated", trucks_visible=has_truck, polygon=""), box)
            for number, track, label, box, has_truck in rows]


def uavdt(root, folder, groups):
    with ZipFile(root / "uavdt-attributes.zip") as archive:
        metadata = {Path(name).stem.removesuffix("_attr"): archive.read(name).decode("ascii").strip()
                    for name in archive.namelist() if name.endswith("_attr.txt")}
    print("UAVDT camera attributes", {key: metadata[key] for key in sorted(groups)}, flush=True)
    annotations_path = root / "uavdt-annotations.zip"
    if not annotations_path.is_file():
        annotations_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip"
    with ZipFile(annotations_path) as archive:
        scenes = annotations(archive, groups)
    entries = index(root / "uavdt_official_catalog.bin")

    def get_photo(group, number):
        path = folder / f"{group}_{number:06}.jpg"
        if not path.is_file():
            path.write_bytes(original_photo(entries[group, number]))
        return path

    results = defaultdict(list)
    for group, frames in sorted(scenes.items()):
        eligible = {number for number in frames if (group, number) in entries}
        with Image.open(get_photo(group, min(eligible))) as photo:
            records = recording("UAVDT reserve", group, frames, photo.size, eligible)
        numbers = sorted({row["frame"] for row, _ in records})
        with ThreadPoolExecutor(max_workers=8) as workers:
            paths = dict(zip(numbers, workers.map(lambda n: get_photo(group, n), numbers), strict=True))
        for row, box in records:
            path = paths[row["frame"]]
            results[path].append((dict(row, photo=path.name), box))
        print(group, len(numbers), "photos", len(records), "targets", flush=True)
    return results


def visdrone(previous, work, folder, group, split):
    meta = work / split / "annotations"
    meta.mkdir(parents=True, exist_ok=True)
    note = meta / f"{group}.txt"
    copyfile(previous / note.name, note)
    frames, entries = inventory(meta, split, cameras={group})
    any_truck = {int(row.split(",")[0]) for row in note.read_text(encoding="ascii").splitlines()
                 if row.split(",")[7] == "6"}
    labelled = {}
    for n, objects in frames[group].items():
        labelled[n] = [(kind, (x, y, w, h), True, track) for track, kind, x, y, w, h in objects]
        if n in any_truck:
            labelled[n].append((9, (0, 0, 0, 0), False, 0))
    available = {n for n in labelled if (group, n) in entries}
    preview = save_photos(entries, folder, [(group, min(available))], split)
    with Image.open(next(iter(preview.values()))) as photo:
        records = recording("VisDrone MOT reserve", group, labelled, photo.size, available)
    keys = sorted({(group, row["frame"]) for row, _ in records})
    paths = save_photos(entries, folder, keys, split)
    results = defaultdict(list)
    for row, box in records:
        path = paths[group, row["frame"]]
        results[path].append((dict(row, photo=path.name), box))
    print(group, len(results), "photos", len(records), "targets", flush=True)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("uavdt", "tracks", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--more-trucks", type=Path, help="Cached VisDrone MOT validation annotations")
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    folder = args.out / "photos"
    folder.mkdir(parents=True, exist_ok=True)
    if args.more_trucks:
        scenes = uavdt(args.uavdt, folder, {"M1003"})
        scenes.update(visdrone(args.more_trucks, args.out, folder, "uav0000117_02622_v", "val"))
    else:
        scenes = uavdt(args.uavdt, folder, {"M0901", "M0902", "M1102"})
        scenes.update(visdrone(args.tracks / "vismot/annotations", args.out, folder,
                               "uav0000119_02301_v", "test-dev"))
    locator = VisDroneLocator(args.model, directml_device=args.device, input_size=AERIAL_INPUT)
    save(args.out, *render(locator, scenes, (("auto", "auto"),), (("requested", REQUESTED_EVIDENCE),), True))


if __name__ == "__main__":
    main()
