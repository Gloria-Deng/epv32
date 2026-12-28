#!/usr/bin/env python3
"""Build the frozen NAT2021 day-14 sample manifest from manual review decisions."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
from collections import defaultdict

import cv2
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
DATA = WORKSPACE / "03_开发复现/第14天航拍样本_20261208"
SOURCE_REVISION = "a2faf5f4326baa2968a6e6992aa65166b1c59479"
SOURCE_URL = "https://huggingface.co/datasets/flora67/AirScape-Dataset"
MIRROR_URL = "https://hf-mirror.com/datasets/flora67/AirScape-Dataset"
OFFICIAL_PROJECT = "https://vision4robotics.github.io/NAT2021/"
OFFICIAL_REPO = "https://github.com/vision4robotics/NAT2021"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def history_audit(sequence_ids: set[str]) -> dict:
    roots = [WORKSPACE / "01_项目源库_整合版/results/bench", WORKSPACE / "03_开发复现"]
    matches = []
    scanned = 0
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".md", ".txt"}:
                continue
            if DATA in path.parents or HERE in path.parents:
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8-sig", errors="ignore")
            found = sorted(sequence for sequence in sequence_ids if sequence in text)
            if found:
                matches.append({"path": str(path.relative_to(WORKSPACE)), "sequences": found})
    return {"scanned_text_files": scanned, "sequence_ids": sorted(sequence_ids), "matches": matches,
            "new_sequence_confirmed": not matches}


def main() -> None:
    selection = json.loads((DATA / "selection.json").read_text(encoding="utf-8"))
    downloads = json.loads((DATA / "candidate_downloads.json").read_text(encoding="utf-8-sig"))
    by_clip = {Path(row["path"]).name: row for row in downloads}
    image_dir = DATA / "final_images"
    preview_dir = DATA / "final_review"
    image_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    for folder in (image_dir, preview_dir):
        for generated in folder.glob("*.jpg"):
            generated.unlink()
    frames, annotations, reviews = [], [], []
    sequence_rows = defaultdict(list)
    for item in selection["frames"]:
        source = DATA / "review_frames" / item["filename"]
        target = image_dir / item["filename"]
        shutil.copy2(source, target)
        clip = by_clip[item["clip"]]
        video = DATA / "raw_videos" / item["clip"]
        if sha256(video) != clip["sha256"]:
            raise RuntimeError(f"source video hash mismatch: {video}")
        capture = cv2.VideoCapture(str(video))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        image_id = f"nat2021_{item['sequence_id']}_{int(item['second']):04d}"
        with Image.open(target) as image:
            width, height = image.size
        frame_number = int(round(item["second"] * fps))
        row = {
            "image_id": image_id, "source": "NAT2021", "source_version": "NAT2021-test",
            "official_sequence_id": item["sequence_id"], "clip": item["clip"], "second": item["second"],
            "frame_number": frame_number, "fps": fps, "vehicle_status": item["vehicle_status"],
            "scene": item["scene"], "confidence": item["confidence"], "width": width, "height": height,
            "image_bytes": target.stat().st_size, "image_sha256": sha256(target),
            "local_image": str(target.relative_to(WORKSPACE)).replace("\\", "/"),
            "source_video": str(video.relative_to(WORKSPACE)).replace("\\", "/"),
            "source_video_bytes": video.stat().st_size, "source_video_sha256": clip["sha256"],
            "source_video_url": clip["url"], "mirror_revision": SOURCE_REVISION,
            "official_project": OFFICIAL_PROJECT, "official_repo": OFFICIAL_REPO,
            "review_note": item["review_note"], "context_note": item["context_note"],
            "freeze_status": "frozen", "fitting_allowed": 0,
        }
        frames.append(row)
        sequence_rows[item["sequence_id"]].append(row)
        reviews.append({"image_id": image_id, "sequence_id": item["sequence_id"], "frame_number": frame_number,
                        "vehicle_status": item["vehicle_status"], "confidence": item["confidence"],
                        "full_frame_viewed": 1, "context_viewed": 1, "decision": item["review_note"],
                        "context_evidence": item["context_note"], "reviewer": selection["reviewer"],
                        "review_date": selection["review_date"]})
        for index, box in enumerate(item["boxes"], 1):
            annotations.append({"annotation_id": f"{image_id}_T{index:02d}", "image_id": image_id,
                                "official_sequence_id": item["sequence_id"], "frame_number": frame_number,
                                "evaluation_class": box["class"], "x1": box["left"], "y1": box["top"],
                                "x2": box["left"] + box["width"], "y2": box["top"] + box["height"],
                                "annotation_source": "manual_full_frame_review"})
        preview = Image.open(target).convert("RGB")
        draw = ImageDraw.Draw(preview)
        for index, box in enumerate(item["boxes"], 1):
            draw.rectangle((box["left"], box["top"], box["left"] + box["width"], box["top"] + box["height"]),
                           outline=(0, 255, 0), width=2)
            draw.text((box["left"], max(0, box["top"] - 14)), f"{index}:{box['class']}", fill=(0, 255, 0))
        preview.save(preview_dir / item["filename"], quality=95)

    write_csv(HERE / "frames.csv", frames)
    write_csv(HERE / "annotations.csv", annotations,
              ["annotation_id", "image_id", "official_sequence_id", "frame_number", "evaluation_class",
               "x1", "y1", "x2", "y2", "annotation_source"])
    write_csv(HERE / "review_decisions.csv", reviews)
    sequences = []
    for sequence, rows in sorted(sequence_rows.items()):
        counts = defaultdict(int)
        for row in rows:
            counts[row["vehicle_status"]] += 1
        sequences.append({"official_sequence_id": sequence, "source": "NAT2021-test",
                          "frames": len(rows), "vehicle_images": counts["vehicle"],
                          "no_vehicle_images": counts["no_vehicle"],
                          "manual_boxes": sum(1 for a in annotations if a["official_sequence_id"] == sequence),
                          "clips": "|".join(sorted({row["clip"] for row in rows})),
                          "frame_numbers": "|".join(str(row["frame_number"]) for row in rows),
                          "sequence_identity_basis": "official NAT2021 test sequence ID preserved in mirror filename"})
    write_csv(HERE / "sequence_manifest.csv", sequences)

    tiles = []
    for row in frames:
        image = Image.open(DATA / "final_images" / Path(row["local_image"]).name).convert("RGB")
        image = ImageOps.contain(image, (400, 225))
        tile = Image.new("RGB", (400, 250), "white")
        tile.paste(image, (0, 0))
        ImageDraw.Draw(tile).text((4, 228), f"{row['image_id']} {row['vehicle_status']} {row['confidence']}", fill="black")
        tiles.append(tile)
    sheet = Image.new("RGB", (1200, ((len(tiles) + 2) // 3) * 250), "#dddddd")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 3) * 400, (index // 3) * 250))
    sheet.save(DATA / "final_review" / "all_frames_contact.jpg", quality=92)

    audit = history_audit({row["official_sequence_id"] for row in frames})
    (HERE / "history_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sources = [
        {"source_id": "official_project", "url": OFFICIAL_PROJECT, "status": "verified",
         "note": "作者项目页：NAT2021-test 180 序列、141k 帧，DJI Mavic Air 2 夜间拍摄。"},
        {"source_id": "official_repo", "url": OFFICIAL_REPO, "status": "verified",
         "note": "官方仓库只含项目网页，不包含数据标注；数据下载链接指向 Google Drive 和百度。" },
        {"source_id": "airscape_mirror", "url": SOURCE_URL, "status": "verified",
         "note": f"二次镜像，非官方新发布；固定 revision {SOURCE_REVISION}，镜像元数据标注 MIT。"},
        {"source_id": "airscape_mirror_files", "url": MIRROR_URL, "status": "verified",
         "note": "通过镜像 API 获取文件大小、LFS SHA-256 和逐视频描述；描述只作查找线索。"},
        {"source_id": "uavdark135", "url": "https://vision4robotics.github.io/project/uavdark135/",
         "status": "not_downloaded", "note": "官方百度分享需要图形验证码，本轮未绕过，未使用该来源。"},
    ]
    write_csv(HERE / "sources.csv", sources)
    summary = {"source": "NAT2021", "source_version": "NAT2021-test", "mirror_revision": SOURCE_REVISION,
               "sequences": len(sequences), "frames": len(frames),
               "vehicle_images": sum(row["vehicle_status"] == "vehicle" for row in frames),
               "no_vehicle_images": sum(row["vehicle_status"] == "no_vehicle" for row in frames),
               "manual_vehicle_boxes": len(annotations), "new_sequence_confirmed": audit["new_sequence_confirmed"],
               "images_root": str(image_dir.relative_to(WORKSPACE)).replace("\\", "/")}
    (HERE / "sample_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
