#!/usr/bin/env python3
"""Verify NAT2021 clips and extract unboxed candidate frames and contact sheets."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
DAY14 = WORKSPACE / "03_开发复现/第14天航拍样本_20261208"
VIDEO_DIR = DAY14 / "raw_videos"
SOURCE_MANIFEST = DAY14 / "candidate_downloads.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_frame(video: Path, second: float) -> tuple[Image.Image, int]:
    capture = cv2.VideoCapture(str(video))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"cannot decode {video.name} at {second}s")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), int(round(second * fps))
    finally:
        capture.release()


def contact_sheet(tiles: list[tuple[Image.Image, str]], path: Path, columns: int = 4) -> None:
    width, height = 320, 202
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "#dddddd")
    for index, (image, label) in enumerate(tiles):
        tile = Image.new("RGB", (width, height), "white")
        tile.paste(ImageOps.contain(image, (width, 180)), (0, 0))
        ImageDraw.Draw(tile).text((4, 184), label, fill="black")
        sheet.paste(tile, ((index % columns) * width, (index // columns) * height))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=94)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    selection = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
    manifest = {Path(row["path"]).name: row for row in json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8-sig"))}
    tree = json.loads((DAY14 / "airscape_test_tree.json").read_text(encoding="utf-8-sig"))
    for row in tree:
        name = Path(row["path"]).name
        manifest.setdefault(name, {"path": row["path"], "size": row["size"], "sha256": row["lfs"]["oid"],
                                   "url": f"https://hf-mirror.com/datasets/flora67/AirScape-Dataset/resolve/{selection['mirror_revision']}/{row['path']}"})
    raw_dir = HERE / "raw_frames"
    no_box_dir = HERE / "review_no_boxes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    no_box_dir.mkdir(parents=True, exist_ok=True)
    frozen = set(selection["frozen_day14_sequences"])
    used = set(frozen)
    sequence_rows, frame_rows, receipts = [], [], []
    for sequence in selection["sequences"]:
        sid = sequence["official_sequence_id"]
        if sid in used:
            raise RuntimeError(f"duplicate or frozen sequence: {sid}")
        used.add(sid)
        clip = sequence["clip"]
        source = manifest[clip]
        video = VIDEO_DIR / clip
        if not video.exists():
            video = HERE / "raw_videos" / clip
        actual_sha = sha256(video)
        if video.stat().st_size != source["size"] or actual_sha != source["sha256"]:
            raise RuntimeError(f"source clip hash mismatch: {clip}")
        capture = cv2.VideoCapture(str(video))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        duration = frame_count / fps
        if max(sequence["context_seconds"] + sequence["selected_seconds"]) >= duration:
            raise RuntimeError(f"selected time outside {clip}")
        context_tiles = []
        for second in sequence["context_seconds"]:
            image, frame_number = read_frame(video, second)
            context_tiles.append((image, f"{sid} {clip} t={second:.1f}s f={frame_number}"))
        contact_sheet(context_tiles, no_box_dir / f"{sid}_context_no_boxes.jpg")
        clip_tiles = []
        step = 0
        while step / 2 < duration:
            second = step / 2
            image, frame_number = read_frame(video, second)
            clip_tiles.append((image, f"{sid} {clip} t={second:.1f}s f={frame_number}"))
            step += 1
        contact_sheet(clip_tiles, no_box_dir / f"{sid}_clip_no_boxes.jpg")
        for second in sequence["selected_seconds"]:
            image, frame_number = read_frame(video, second)
            image_id = f"day15_{sid}_{int(round(second * 1000)):04d}"
            relative = raw_dir / f"{image_id}.jpg"
            image.save(relative, quality=95, subsampling=0)
            frame_rows.append({
                "image_id": image_id,
                "source": "NAT2021",
                "source_version": "NAT2021-test",
                "official_sequence_id": sid,
                "split": sequence["split"],
                "road_use": sequence["road_use"],
                "scene": sequence["scene"],
                "clip": clip,
                "second": second,
                "frame_number": frame_number,
                "fps": fps,
                "source_clip_frame_count": frame_count,
                "source_clip_duration_seconds": round(duration, 6),
                "width": width,
                "height": height,
                "image_bytes": relative.stat().st_size,
                "image_sha256": sha256(relative),
                "local_image": relative.relative_to(WORKSPACE).as_posix(),
                "source_video": video.relative_to(WORKSPACE).as_posix(),
                "source_video_bytes": video.stat().st_size,
                "source_video_sha256": actual_sha,
                "source_video_url": source["url"],
                "mirror_revision": selection["mirror_revision"],
                "license_note": selection["license_note"],
                "review_status": "candidate",
                "first_reviewer": selection["first_reviewer"],
                "second_reviewer": "",
                "freeze_status": "candidate",
                "fitting_allowed": 0,
                "selection_note": sequence["selection_note"],
            })
        sequence_rows.append({
            "official_sequence_id": sid,
            "split": sequence["split"],
            "road_use": sequence["road_use"],
            "scene": sequence["scene"],
            "selected_clip": clip,
            "selected_frames": len(sequence["selected_seconds"]),
            "selected_seconds": ";".join(f"{value:g}" for value in sequence["selected_seconds"]),
            "fps": fps,
            "clip_frame_count": frame_count,
            "clip_duration_seconds": round(duration, 6),
            "source_video_url": source["url"],
            "mirror_revision": selection["mirror_revision"],
            "license_note": selection["license_note"],
            "review_status": "candidate",
            "first_reviewer": selection["first_reviewer"],
            "second_reviewer": "",
            "freeze_status": "candidate",
            "selection_note": sequence["selection_note"],
        })
        receipts.append({"clip": clip, "sequence": sid, "bytes": video.stat().st_size,
                         "sha256": actual_sha, "sha256_match": True, "url": source["url"],
                         "mirror_revision": selection["mirror_revision"]})
    write_csv(HERE / "sequence_summary.csv", sequence_rows)
    write_csv(HERE / "frames_candidate.csv", frame_rows)
    (HERE / "source_receipts.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verified {len(receipts)} clips; extracted {len(frame_rows)} frames in {len(sequence_rows)} sequences")


if __name__ == "__main__":
    main()
