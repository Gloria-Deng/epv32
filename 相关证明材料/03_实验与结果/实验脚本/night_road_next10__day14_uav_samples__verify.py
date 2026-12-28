#!/usr/bin/env python3
"""Verify day-14 sample files and write the machine-readable final summary."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, default=HERE / "evaluation_board")
    parser.add_argument("--require-board", action="store_true")
    parser.add_argument("--workspace", type=Path, help="original workspace root containing 03_开发复现")
    parser.add_argument("--data-root", type=Path, help="directory containing the frozen frame JPG files")
    args = parser.parse_args()
    image_workspace = args.workspace.resolve() if args.workspace else WORKSPACE

    def resolve_image(row: dict) -> Path:
        if args.data_root:
            nested = args.data_root / row["local_image"]
            return nested if nested.is_file() else args.data_root / Path(row["local_image"]).name
        return image_workspace / row["local_image"]
    if not args.evaluation.is_dir() and (HERE / "evaluation_host").is_dir():
        args.evaluation = HERE / "evaluation_host"
    frames = read_csv(HERE / "frames.csv")
    annotations = read_csv(HERE / "annotations.csv")
    reviews = read_csv(HERE / "review_decisions.csv")
    sequences = read_csv(HERE / "sequence_manifest.csv")
    evaluation = json.loads((args.evaluation / "summary.json").read_text(encoding="utf-8"))
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append({"name": name, "passed": bool(ok)})

    check("12 frozen frames", len(frames) == 12)
    check("6 vehicle and 6 no-vehicle frames", Counter(r["vehicle_status"] for r in frames) == {"vehicle": 6, "no_vehicle": 6})
    check("5 official sequences", len(sequences) == 5)
    check("3 road and 3 non-road no-vehicle frames", sum(
        r["vehicle_status"] == "no_vehicle" and ("道路" in r["scene"] or "路面" in r["scene"]) for r in frames) == 3 and sum(
        r["vehicle_status"] == "no_vehicle" and not ("道路" in r["scene"] or "路面" in r["scene"]) for r in frames) == 3)
    check("24 manual vehicle boxes", len(annotations) == 24)
    check("all frames manually reviewed with context", len(reviews) == 12 and all(
        r["full_frame_viewed"] == "1" and r["context_viewed"] == "1" for r in reviews))
    check("negative frames have no boxes", all(not a["image_id"] in {r["image_id"] for r in frames if r["vehicle_status"] == "no_vehicle"} for a in annotations))
    image_hash_ok = True
    video_hash_ok = True
    boxes_ok = True
    for row in frames:
        image = resolve_image(row)
        image_hash_ok &= image.is_file() and sha256(image) == row["image_sha256"]
        if not args.data_root:
            video = image_workspace / row["source_video"]
            video_hash_ok &= video.is_file() and sha256(video) == row["source_video_sha256"]
    for row in annotations:
        frame = next(item for item in frames if item["image_id"] == row["image_id"])
        boxes_ok &= 0 <= float(row["x1"]) < float(row["x2"]) <= int(frame["width"])
        boxes_ok &= 0 <= float(row["y1"]) < float(row["y2"]) <= int(frame["height"])
    check("frame SHA-256 values match", image_hash_ok)
    check("source video SHA-256 values match" if not args.data_root else "source video check skipped for frame-only data root", video_hash_ok)
    check("manual boxes are inside frame bounds", boxes_ok)
    audit = json.loads((HERE / "history_audit.json").read_text(encoding="utf-8"))
    check("sequence IDs absent from historical manifests", audit["new_sequence_confirmed"])
    check("evaluation has both configurations", set(evaluation["configs"]) == {"production_night", "normal_aerial"})
    check("evaluation has no errors", not evaluation["errors"])
    check("normal road entry class used", evaluation["normal_entry_class_verified"])
    if args.require_board:
        check("board evaluation completed", evaluation["evaluation_method"] == "pynq_z2")
    class_counts = Counter(row["evaluation_class"] for row in annotations)
    config_metrics = {key: value["metrics"] for key, value in evaluation["configs"].items()}
    primary = config_metrics["production_night"]
    per_image = read_csv(args.evaluation / "per_image.csv")
    scene_by_image = {row["image_id"]: row["scene"] for row in frames}

    def negative_breakdown(config_id: str) -> dict:
        rows = [row for row in per_image if row["config"] == config_id and row["vehicle_status"] == "no_vehicle"]
        road = [row for row in rows if ("道路" in scene_by_image[row["image_id"]] or "路面" in scene_by_image[row["image_id"]])]
        nonroad = [row for row in rows if not ("道路" in scene_by_image[row["image_id"]] or "路面" in scene_by_image[row["image_id"]])]
        def metrics(items):
            return {"images": len(items), "legacy_reports": sum(int(row["legacy_reported_vehicle"]) for row in items),
                    "located_reports": sum(int(row["reported_vehicle"]) for row in items)}
        return {"total": metrics(rows), "road": metrics(road), "nonroad": metrics(nonroad)}

    all_passed = all(item["passed"] for item in checks)
    board_evidence = None
    if evaluation["evaluation_method"] == "pynq_z2":
        receipts = [json.loads(line) for line in (args.evaluation / "raw_receipts.jsonl").read_text(encoding="utf-8").splitlines()]
        inferences = [row for row in receipts if row.get("event") == "inference"]
        board_evidence = {
            "inferences": len(inferences),
            "by_config": dict(Counter(row["config"] for row in inferences)),
            "clock_mhz": sorted({row["receipt"].get("clock_mhz") for row in inferences}),
            "errors": [row for row in receipts if row.get("event") == "error"],
        }
    limitations = [
        "UAVDark135 官方百度分享需要图形验证码，本轮未绕过，最终使用 NAT2021 二次镜像。",
        "AirScape 是二次镜像，不是官方新发布；固定 revision a2faf5f4326baa2968a6e6992aa65166b1c59479，镜像元数据标注 MIT，原始数据集许可未单独核实。",
        "NAT2021 是单目标跟踪基准，本任务没有把跟踪框当检测真值；24 个框来自整帧和前后文人工复核，只覆盖可辨识车辆。",
        "6 张无车图分为 3 张夜间桥梁路面远景和 3 张园区步道；N05005 的 3 张桥梁图很暗，置信度为中等。道路与步道误报分别统计。", 
        "正式定位在 N01006 的两帧未检出车辆，板端评估的有车目标覆盖较低；不能据此宣称道路模型已解决夜间航拍漏检。",
        "样本只有 5 个序列、12 帧，道路负样本只有 3 帧且很暗；不能据此估计稳定的跨序列误报率。",
    ]
    if evaluation["evaluation_method"] != "pynq_z2":
        limitations.append("本轮只完成主机定位＋整数参考分类，未取得实板结果；板端网络可达不等于已完成实板评估。")
    summary = {
        "source": {
            "name": "NAT2021", "version": "NAT2021-test",
            "official_project": "https://vision4robotics.github.io/NAT2021/",
            "official_repo": "https://github.com/vision4robotics/NAT2021",
            "download_mirror": "https://huggingface.co/datasets/flora67/AirScape-Dataset",
            "mirror_revision": "a2faf5f4326baa2968a6e6992aa65166b1c59479",
            "mirror_is_official_release": False,
        },
        "sequence_count": len(sequences), "frame_count": len(frames),
        "vehicle_image_count": primary["vehicle_images"], "no_vehicle_image_count": primary["no_vehicle_images"],
        "vehicle_count": len(annotations), "car_count": class_counts["car"], "truck_count": class_counts["truck"],
        "positive_sequence_count": 3, "negative_sequence_count": 2,
        "evaluation_method": evaluation["evaluation_method"],
        "image_root": str(args.data_root.resolve() if args.data_root else image_workspace),
        "positive_coverage": {
            "selected_targets": primary["selected_targets"], "vehicle_targets": primary["vehicle_targets"],
            "selected_and_correct": primary["selected_and_correct"],
            "missed_targets": primary["vehicle_targets"] - primary["selected_and_correct"],
            "vehicle_images_reported": primary["vehicle_images_reported"],
            "vehicle_images_unlocated": primary["vehicle_images_unlocated"],
        },
        "no_vehicle_false_positives": {
            "production_night": negative_breakdown("production_night"),
            "normal_aerial": negative_breakdown("normal_aerial"),
        },
        "false_positive_location": "普通航拍档唯一有效框误报位于 N05005 第0秒帧的背景亮灯建筑，不在前景桥面；不能解释为桥面车辆误判。",
        "board_evidence": board_evidence,
        "configs": config_metrics, "all_passed": all_passed, "checks": checks, "limitations": limitations,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
