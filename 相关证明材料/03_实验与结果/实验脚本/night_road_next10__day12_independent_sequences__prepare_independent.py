#!/usr/bin/env python3
"""Build a frozen list of BDD100K night images absent from historical manifests.

The UUID prefix is only a conservative filename grouping. It is not treated as
an official video, drive, or capture-sequence identifier. Only manifests and
small review sheets are written here; original JPEGs stay in the public ZIP.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import struct
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
BDD_LABELS = Path("E:/codexproject/night_independent_20261207/bdd100k_labels.zip")
BDD_IMAGES_URL = "http://128.32.162.150/bdd100k/bdd100k_images_100k.zip"
BDD_SAMPLES = Path("E:/codexproject/epv32_road_views_20261205/bdd-samples.json")
UAVDT_ATTRIBUTES = Path("E:/codexproject/epv32_aerial_vehicle_20261205/uavdt-attributes.zip")
UAVDT_ANNOTATIONS = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip")
VEHICLE_LABELS = {"car", "truck", "bus", "train", "motor", "bike"}
ROAD_SCENES = {"city street", "highway", "residential"}
BDD_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{8}(?![0-9a-f])")
UAVDT_GROUP = re.compile(r"(?<![A-Za-z0-9])M\d{4}(?!\d)")


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def historical_references() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    bdd: dict[str, set[str]] = defaultdict(set)
    uavdt: dict[str, set[str]] = defaultdict(set)
    for path in BENCH.rglob("*"):
        if path.is_relative_to(HERE):
            continue
        if path.suffix.lower() not in {".csv", ".json", ".md", ".txt"}:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(BENCH).as_posix()
        for match in BDD_ID.findall(text):
            bdd[match[:8]].add(relative)
        for match in UAVDT_GROUP.findall(text):
            uavdt[match].add(relative)
    if BDD_SAMPLES.is_file():
        samples = json.loads(BDD_SAMPLES.read_text(encoding="utf-8"))["samples"]
        for sample in samples:
            photo = Path(sample["filepath"]).stem
            bdd[photo[:8]].add("external:E:/codexproject/epv32_road_views_20261205/bdd-samples.json")
    return bdd, uavdt


class RemoteZip:
    def __init__(self, url: str):
        self.url = url
        self.session = requests.Session()
        response = self.session.head(url, timeout=30, allow_redirects=True)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        tail = self._range(max(0, self.size - 65557), self.size - 1)
        position = tail.rfind(b"PK\x05\x06")
        if position < 0:
            raise ValueError("ZIP end record not found")
        record = tail[position:position + 22]
        directory_size, directory_offset = struct.unpack_from("<II", record, 12)
        if directory_offset == 0xffffffff or directory_size == 0xffffffff:
            locator = tail[position - 20:position]
            if locator[:4] != b"PK\x06\x07":
                raise ValueError("ZIP64 locator not found")
            zip64_offset = struct.unpack_from("<Q", locator, 8)[0]
            zip64_record = self._range(zip64_offset, zip64_offset + 55)
            if zip64_record[:4] != b"PK\x06\x06":
                raise ValueError("ZIP64 end record not found")
            directory_size, directory_offset = struct.unpack_from("<QQ", zip64_record, 40)
        chunk_size = 128 * 1024
        ranges = [(first, min(first + chunk_size, directory_offset + directory_size) - 1)
                  for first in range(directory_offset, directory_offset + directory_size, chunk_size)]
        with ThreadPoolExecutor(max_workers=8) as workers:
            parts = list(workers.map(lambda bounds: self._range(*bounds), ranges))
        directory = b"".join(parts)
        self.members: dict[str, tuple[int, int, int, int]] = {}
        cursor = 0
        while cursor < len(directory) and directory[cursor:cursor + 4] == b"PK\x01\x02":
            method = struct.unpack_from("<H", directory, cursor + 10)[0]
            checksum, packed_size, _ = struct.unpack_from("<3I", directory, cursor + 16)
            name_length, extra_length, comment_length = struct.unpack_from("<3H", directory, cursor + 28)
            offset = struct.unpack_from("<I", directory, cursor + 42)[0]
            start = cursor + 46
            name = directory[start:start + name_length].decode("utf-8")
            extra_start = start + name_length
            extra = directory[extra_start:extra_start + extra_length]
            if offset == 0xffffffff:
                extra_cursor = 0
                while extra_cursor + 4 <= len(extra):
                    extra_id, extra_size = struct.unpack_from("<HH", extra, extra_cursor)
                    if extra_id == 1:
                        offset = struct.unpack_from("<Q", extra, extra_cursor + 4)[0]
                        break
                    extra_cursor += 4 + extra_size
            self.members[name] = (offset, packed_size, method, checksum)
            cursor = start + name_length + extra_length + comment_length

    def _range(self, first: int, last: int) -> bytes:
        expected = last - first + 1
        for attempt in range(3):
            chunks = []
            received = 0
            try:
                with self.session.get(self.url, headers={"Range": f"bytes={first}-{last}"},
                                      timeout=(15, 90), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206:
                        raise OSError(f"Unexpected range status {response.status_code} for {first}-{last}")
                    for chunk in response.iter_content(64 * 1024):
                        received += len(chunk)
                        if received > expected:
                            raise OSError(f"Range response exceeded requested length for {first}-{last}")
                        chunks.append(chunk)
                if received != expected:
                    raise OSError(f"Unexpected range response {first}-{last}: {received} bytes")
                return b"".join(chunks)
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
        raise RuntimeError("Unreachable")

    def read(self, member: str) -> bytes:
        offset, packed_size, method, checksum = self.members[member]
        header = self._range(offset, offset + 29)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"Unexpected local ZIP entry for {member}")
        name_length, extra_length = struct.unpack_from("<HH", header, 26)
        begin = offset + 30 + name_length + extra_length
        compressed = self._range(begin, begin + packed_size - 1)
        body = zlib.decompress(compressed, -15) if method == 8 else compressed
        if zlib.crc32(body) != checksum:
            raise ValueError(f"CRC mismatch for {member}")
        return body


def bdd_catalog() -> list[dict]:
    rows = []
    with ZipFile(BDD_LABELS) as archive:
        for member in archive.namelist():
            if not member.endswith(".json"):
                continue
            data = json.loads(archive.read(member))
            attributes = data["attributes"]
            if attributes.get("timeofday") != "night" or attributes.get("scene") not in ROAD_SCENES:
                continue
            objects = [obj for frame in data.get("frames", []) for obj in frame.get("objects", [])]
            vehicles = [obj for obj in objects if obj.get("category") in VEHICLE_LABELS]
            split = member.split("/")[1]
            photo = Path(member).stem + ".jpg"
            counts = Counter(obj["category"] for obj in vehicles)
            rows.append({
                "photo": photo,
                "sequence": photo.split("-")[0],
                "dataset_split": split,
                "source": "BDD100K 100K",
                "view": "dashcam",
                "timeofday": "night",
                "scene": attributes["scene"],
                "weather": attributes.get("weather", ""),
                "all_object_count": len(objects),
                "vehicle_count": len(vehicles),
                "car_count": counts["car"],
                "truck_count": counts["truck"],
                "other_vehicle_count": sum(counts[name] for name in ("bus", "train", "motor", "bike")),
                "has_vehicle": int(bool(vehicles)),
                "empty_vehicle_annotation": int(not vehicles),
                "label_member": member,
                "remote_image_member": f"100k/{split}/{photo}",
                "remote_image_url": BDD_IMAGES_URL,
            })
    return rows


def choose_candidates(rows: list[dict], used_bdd: dict[str, set[str]]) -> tuple[list[dict], list[dict]]:
    fresh = [row for row in rows if row["sequence"] not in used_bdd]
    no_vehicle_pool = [row for row in fresh if row["empty_vehicle_annotation"] and row["dataset_split"] == "train"]
    positive_pool = [row for row in fresh if row["truck_count"] > 0 and row["dataset_split"] == "train"]
    selected_no_vehicle = []
    for scene in ("city street", "highway", "residential"):
        group = sorted((row for row in no_vehicle_pool if row["scene"] == scene), key=lambda row: row["photo"])
        selected_no_vehicle.extend(group[:8])
    used_sequences = {row["sequence"] for row in selected_no_vehicle}
    selected_positive = []
    for scene in ("city street", "highway", "residential"):
        group = sorted((row for row in positive_pool if row["scene"] == scene and row["sequence"] not in used_sequences),
                       key=lambda row: (-row["truck_count"], row["photo"]))
        selected_positive.extend(group[:4])
    return selected_no_vehicle, selected_positive


def candidate_rows(no_vehicle: list[dict], positive: list[dict], used_bdd: dict[str, set[str]]) -> list[dict]:
    rows = []
    for kind, selected in (("no_vehicle_candidate", no_vehicle), ("vehicle_positive", positive)):
        for row in selected:
            item = dict(row)
            item.update({
                "candidate_kind": kind,
                "review_status": "pending_visual_review" if kind == "no_vehicle_candidate" else "official_annotations",
                "review_reason": "Official label has no car/truck/bus/train/motor/bike; visual confirmation required"
                                 if kind == "no_vehicle_candidate" else "Official label contains vehicle boxes",
                "historical_relation": "image and UUID prefix absent from scanned project results and BDD sample index",
                "historical_reference_count": len(used_bdd.get(row["sequence"], set())),
                "official_video_id": "",
                "capture_sequence_status": "unverified; UUID prefix is not an official video or drive ID",
                "independence_status": "image_unreferenced_only",
                "recommended_use": "candidate_only_until_sequence_and_visual_review" if kind == "no_vehicle_candidate" else "candidate_only_until_sequence_review",
                "fitting_allowed": 0,
            })
            rows.append(item)
    return rows


def contact_sheet(archive: RemoteZip, rows: list[dict], path: Path, enhanced: bool) -> None:
    columns = 3 if enhanced else 4
    tile_width, image_height = 320, 180
    tile_height = (image_height * 2 + 44) if enhanced else (image_height + 44)
    rows_count = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows_count * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    with ThreadPoolExecutor(max_workers=8) as workers:
        payloads = list(workers.map(lambda row: archive.read(row["remote_image_member"]), rows))
    for index, (row, payload) in enumerate(zip(rows, payloads, strict=True)):
        offset, packed_size, method, checksum = archive.members[row["remote_image_member"]]
        row.update({"zip_offset": offset, "zip_packed_size": packed_size, "zip_method": method,
                    "zip_crc32": checksum})
        row["bytes"] = len(payload)
        row["sha256"] = hashlib.sha256(payload).hexdigest()
        with Image.open(io.BytesIO(payload)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            row["width"], row["height"] = image.size
            original = ImageOps.contain(image, (tile_width, image_height))
            x = (index % columns) * tile_width
            y = (index // columns) * tile_height
            sheet.paste(original, (x, y))
            if enhanced:
                bright = ImageEnhance.Brightness(image).enhance(2.2)
                bright = ImageEnhance.Contrast(bright).enhance(1.15)
                bright = ImageOps.contain(bright, (tile_width, image_height))
                sheet.paste(bright, (x, y + image_height))
            draw.text((x + 4, y + image_height * (2 if enhanced else 1) + 3), row["photo"], fill="black")
            draw.text((x + 4, y + image_height * (2 if enhanced else 1) + 19),
                      f"{row['scene']} vehicles={row['vehicle_count']} trucks={row['truck_count']}", fill="black")
    sheet.save(path, quality=88)


def uavdt_audit(used_uavdt: dict[str, set[str]]) -> list[dict]:
    groups = {}
    with ZipFile(UAVDT_ATTRIBUTES) as archive:
        for member in archive.namelist():
            if "/test/" not in member or not member.endswith("_attr.txt"):
                continue
            group = Path(member).stem.removesuffix("_attr").strip()
            values = tuple(int(value) for value in archive.read(member).decode("ascii").strip().split(","))
            groups[group] = {"camera": "bird" if values[8] else "side" if values[7] else "front",
                             "night": bool(values[1])}
    stats = {}
    with ZipFile(UAVDT_ANNOTATIONS) as archive:
        for member in archive.namelist():
            if not member.endswith("_gt_whole.txt"):
                continue
            group = Path(member).stem.removesuffix("_gt_whole")
            records = [tuple(map(int, line.split(","))) for line in archive.read(member).decode("ascii").splitlines()]
            stats[group] = (len(records), len({row[0] for row in records}), Counter(row[8] for row in records))
    rows = []
    for group, values in sorted(groups.items()):
        if not values["night"]:
            continue
        count, frames, classes = stats[group]
        rows.append({
            "source": "UAVDT benchmark M test",
            "view": f"aerial_{values['camera']}",
            "sequence": group,
            "timeofday": "night",
            "annotation_rows": count,
            "annotated_frames": frames,
            "car_count": classes[1],
            "truck_count": classes[2],
            "other_vehicle_count": classes[3],
            "historical_reference_count": len(used_uavdt.get(group, set())),
            "historical_relation": "already referenced in project results" if group in used_uavdt else "not referenced",
            "new_sequence_available": int(group not in used_uavdt),
            "no_vehicle_evidence": "No explicit empty-frame annotation was found; missing rows are not treated as empty labels",
        })
    return rows


def main() -> None:
    used_bdd, used_uavdt = historical_references()
    catalog = bdd_catalog()
    no_vehicle, positive = choose_candidates(catalog, used_bdd)
    archive = RemoteZip(BDD_IMAGES_URL)
    contact_sheet(archive, no_vehicle, HERE / "review_bdd_no_vehicle_candidates.jpg", enhanced=True)
    contact_sheet(archive, positive, HERE / "review_bdd_vehicle_candidates.jpg", enhanced=False)
    selected = candidate_rows(no_vehicle, positive, used_bdd)
    write_csv(HERE / "candidate_manifest.csv", selected)
    write_csv(HERE / "uavdt_night_sequence_audit.csv", uavdt_audit(used_uavdt))
    summary = {
        "bdd_label_archive": str(BDD_LABELS),
        "bdd_image_archive_url": BDD_IMAGES_URL,
        "bdd_image_archive_bytes": archive.size,
        "historical_bdd_sequences_scanned": len(used_bdd),
        "historical_uavdt_groups_scanned": len(used_uavdt),
        "night_road_catalog_rows": len(catalog),
        "night_road_empty_vehicle_annotation_candidates": sum(row["empty_vehicle_annotation"] for row in catalog),
        "unreferenced_train_empty_vehicle_annotation_candidates": sum(
            row["empty_vehicle_annotation"] and row["dataset_split"] == "train" and row["sequence"] not in used_bdd
            for row in catalog),
        "selected_no_vehicle_for_visual_review": len(no_vehicle),
        "selected_vehicle_positive": len(positive),
        "selected_positive_trucks": sum(row["truck_count"] for row in positive),
        "confirmed_new_capture_sequences": 0,
        "sequence_independence": "unverified; BDD UUID prefix is not an official video/drive identifier",
        "fitting_allowed": 0,
    }
    write_json(HERE / "preparation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
