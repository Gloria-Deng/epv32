#!/usr/bin/env python3
"""Evaluate frozen NAT2021 frames through the normal road entry on host or PYNQ-Z2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[3]
WORKSPACE = HERE.parents[4]
ROOT = PACKAGE_ROOT if (PACKAGE_ROOT / "tools").is_dir() else WORKSPACE / "01_项目源库_整合版"
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import run_shared_inference as shared
from vehicle_matching import assign_unique, iou_xyxy
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation

CONFIGS = {
    "production_night": {
        "name": "生产夜间档＋正式定位",
        "overlay": ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz",
        "classifier": ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected",
    },
    "normal_aerial": {
        "name": "普通航拍入口＋正式定位",
        "overlay": ROOT / "03_实验与结果/results/pynq_z2/image_aerial_vehicle_30mhz",
        "classifier": ROOT / "03_实验与结果/results/bench/image_aerial_vehicle_20261205/weights/small_ordinary_plain",
    },
}
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
CLASS_IDS = {"car": 1, "truck": 9}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows: list[dict], targets: list[dict]) -> dict:
    negatives = [row for row in rows if row["vehicle_status"] == "no_vehicle"]
    positives = [row for row in rows if row["vehicle_status"] == "vehicle"]
    positive_ids = {row["image_id"] for row in positives}
    selected = [row for row in targets if row["image_id"] in positive_ids]
    return {
        "images": len(rows), "vehicle_images": len(positives), "no_vehicle_images": len(negatives),
        "vehicle_targets": len(selected), "selected_targets": sum(int(row["selected"]) for row in selected),
        "selected_and_correct": sum(int(row["selected_and_correct"]) for row in selected),
        "vehicle_images_reported": sum(int(row["reported_vehicle"]) for row in positives),
        "vehicle_images_unlocated": sum(not int(row["locator_found"]) for row in positives),
        "legacy_no_vehicle_reports": sum(int(row["legacy_reported_vehicle"]) for row in negatives),
        "located_no_vehicle_reports": sum(int(row["reported_vehicle"]) for row in negatives),
        "no_vehicle_unlocated": sum(not int(row["locator_found"]) for row in negatives),
        "no_vehicle_unconfirmed": sum(row["road_status"] == "vehicle_unconfirmed" for row in negatives),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "evaluation_host")
    parser.add_argument("--config", choices=tuple(CONFIGS), action="append")
    parser.add_argument("--workspace", type=Path, help="original workspace root containing 03_开发复现")
    parser.add_argument("--data-root", type=Path, help="directory containing the frozen frame JPG files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    image_workspace = args.workspace.resolve() if args.workspace else WORKSPACE

    def resolve_image(frame: dict) -> Path:
        if args.data_root:
            nested = args.data_root / frame["local_image"]
            return nested if nested.is_file() else args.data_root / Path(frame["local_image"]).name
        return image_workspace / frame["local_image"]
    frames = read_csv(HERE / "frames.csv")
    annotations = read_csv(HERE / "annotations.csv")
    if not all(row["freeze_status"] == "frozen" and row["fitting_allowed"] == "0" for row in frames):
        raise RuntimeError("sample manifest is not frozen")
    by_image = defaultdict(list)
    for row in annotations:
        by_image[row["image_id"]].append(row)
    selected_configs = args.config or list(CONFIGS)
    all_image_rows, all_target_rows, config_summaries, errors = [], [], {}, []
    raw_path = args.out / "raw_receipts.jsonl"
    raw_path.unlink(missing_ok=True)
    for config_id in selected_configs:
        config = CONFIGS[config_id]
        size, reference = image_reference(config["classifier"], True)
        preparation = RoadPreparation("aerial", locator_model=LOCATOR)
        board = None
        backend = "host_reference"
        if not args.host_only:
            password = os.environ.get("EPV32_DEMO_PASSWORD")
            if not password:
                raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use run_evaluation.ps1")
            try:
                board = shared.Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                                     os.environ.get("EPV32_DEMO_USER") or "xilinx", password,
                                     live_image_clock=30.303, live_image_folder=f"epv32-day14-{config_id}",
                                     overlay_dir=config["overlay"], shared=True, prefer_resident=False)
                ready = board.run()
                if ready.get("error"):
                    raise RuntimeError(ready["error"])
                backend = "pynq_z2"
                with raw_path.open("a", encoding="utf-8") as raw:
                    raw.write(json.dumps({"event": "connected", "config": config_id, "receipt": ready},
                                         ensure_ascii=False) + "\n")
            except Exception as exc:
                errors.append({"config": config_id, "stage": "connect", "error": str(exc)})
                board = None
                backend = "host_reference"
        image_rows, target_rows = [], []
        try:
            for index, frame in enumerate(frames, 1):
                path = resolve_image(frame)
                with path.open("rb") as stream:
                    pixels, _ = preparation.prepare(stream, size)
                host_scores = reference(pixels[None])[0].astype(np.int16)
                selection = preparation.last_selection
                board_scores = None
                receipt = None
                if board is not None:
                    receipt = board.run(image=pixels.tobytes(), adaptive=False, model="image10")
                    with raw_path.open("a", encoding="utf-8") as raw:
                        raw.write(json.dumps({"event": "inference", "config": config_id,
                                              "image_id": frame["image_id"], "receipt": receipt},
                                             ensure_ascii=False) + "\n")
                    if receipt.get("error"):
                        raise RuntimeError(receipt["error"])
                    board_scores = np.asarray(receipt["final_scores"], dtype=np.int16)
                    if not np.array_equal(board_scores, host_scores):
                        raise RuntimeError(f"board/reference score mismatch for {frame['image_id']}")
                scores = board_scores if board_scores is not None else host_scores
                prediction = int(scores.argmax())
                road = decide_road(selection, prediction)
                chosen = selection["chosen_pixels"]
                record = {
                    "config": config_id, "backend": backend, "image_id": frame["image_id"],
                    "source": frame["source"], "official_sequence_id": frame["official_sequence_id"],
                    "frame_number": frame["frame_number"], "vehicle_status": frame["vehicle_status"],
                    "confidence": frame["confidence"], "locator_found": int(selection["found"]),
                    "chosen_left": chosen[0], "chosen_top": chosen[1], "chosen_width": chosen[2], "chosen_height": chosen[3],
                    "chosen_confidence": selection["chosen"][4], "prediction": prediction,
                    "predicted_class_name": CLASSES[prediction], "legacy_reported_vehicle": int(prediction in {1, 9}),
                    "reported_vehicle": int(road["report_vehicle"]), "road_status": road["status"],
                    "host_board_scores_match": int(board is not None),
                    "board_cycles": receipt.get("image_cycles") if receipt else "",
                    "board_clock_mhz": receipt.get("clock_mhz") if receipt else "",
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                }
                image_rows.append(record)
                if frame["vehicle_status"] == "no_vehicle" and road["report_vehicle"]:
                    preview = Image.open(path).convert("RGB")
                    draw = ImageDraw.Draw(preview)
                    draw.rectangle((chosen[0], chosen[1], chosen[0] + chosen[2], chosen[1] + chosen[3]),
                                   outline=(255, 0, 0), width=3)
                    preview.save(args.out / f"false_positive_{frame['image_id']}.jpg", quality=95)
                truths = by_image[frame["image_id"]]
                detections = ([{"output_id": "0", "box": chosen}]
                              if selection["found"] else [])
                assignments = assign_unique(detections, truths, box_format="xywh")
                selected_ids = {match["annotation_id"] for match in assignments}
                for truth in truths:
                    overlap = iou_xyxy(chosen, truth, box_format="xywh")
                    selected = truth["annotation_id"] in selected_ids
                    correct = bool(selected and CLASS_IDS.get(truth["evaluation_class"]) == prediction)
                    target_rows.append({"config": config_id, "backend": backend, "image_id": frame["image_id"],
                                        "official_sequence_id": frame["official_sequence_id"],
                                        "annotation_id": truth["annotation_id"],
                                        "evaluation_class": truth["evaluation_class"], "selected": int(selected),
                                        "selected_and_correct": int(correct), "chosen_iou": overlap,
                                        "prediction": prediction, "road_status": road["status"]})
                print(f"{config_id} {index}/{len(frames)} {frame['image_id']} "
                      f"located={int(selection['found'])} pred={CLASSES[prediction]} report={int(road['report_vehicle'])}",
                      flush=True)
        finally:
            if board is not None:
                board.close()
        all_image_rows.extend(image_rows)
        all_target_rows.extend(target_rows)
        config_summaries[config_id] = {"name": config["name"], "backend": backend,
                                       "overlay": str(config["overlay"]), "classifier": str(config["classifier"]),
                                       "locator": str(LOCATOR), "metrics": summarize(image_rows, target_rows)}
    write_csv(args.out / "per_image.csv", all_image_rows)
    write_csv(args.out / "per_target.csv", all_target_rows)
    summary = {"evaluation_method": "pynq_z2" if not args.host_only and not errors else "host_reference",
               "fitting_used": False, "frames": len(frames), "sequences": len({r['official_sequence_id'] for r in frames}),
               "manual_vehicle_boxes": len(annotations), "configs": config_summaries, "errors": errors,
               "normal_entry_class_verified": shared.RoadPreparation is RoadPreparation,
               "image_root": str(args.data_root.resolve() if args.data_root else image_workspace),
               "locator_sha256": sha256(LOCATOR),
               "overlay_sha256": {key: sha256(CONFIGS[key]["overlay"] / "epv32_pynq.bit") for key in selected_configs},
               "firmware_sha256": {key: sha256(CONFIGS[key]["overlay"] / "image10.bin") for key in selected_configs}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors and not args.host_only:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
