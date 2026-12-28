#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-segment night independent evaluation & 4-level loss funnel (7 segments, 33 frames).

Evaluates the official PYNQ-Z2 12x12 INT8 road pipeline (`RoadPreparation(mode="aerial")`
+ `image_cifar102_adaptation_20261205/vehicle_selected` + `decide_road`) AND annotated-box
Replay (`road_box=(x,y,w,h), road_box_mode="replay"`) on the 7 newly curated same-segment
BDD100K MOT night segments (33 scored frames: 21 truck frames / 9 truck tracks + 12 confirmed
no-vehicle frames across the same sequences).

Produces:
  - same_segment_frames.csv
  - same_segment_trucks.csv
  - same_segment_tracks.csv
  - same_segment_summary.csv
  - waterfall_funnel.json
  - README.md
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
WORKSPACE = ROOT.parent

for path in (
    ROOT / "flow",
    ROOT / "tools",
    BENCH / "image_vehicle_locator_20261205",
    BENCH / "night_road_next10/day15_release/ordinary_file_timing_20261210",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from atomic_json import write_json_atomic
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation
from vehicle_matching import assign_unique, iou_xyxy

VEHICLE_MODEL = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
AERIAL_CONFIDENCE = 0.20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _resolve_batch_dirs(data_root: Path | None, workspace: Path) -> list[tuple[str, Path, str, str]]:
    if data_root is not None:
        base = data_root.resolve()
        if (base / "batch1_5segs").is_dir() and (base / "batch2_2segs").is_dir():
            return [
                ("batch1_5segs", base / "batch1_5segs", "独立评估清单.csv", "独立官方车辆标注.csv"),
                ("batch2_2segs", base / "batch2_2segs", "独立评估清单.csv", "独立车辆标注.csv"),
            ]
        return [
            ("batch1_5segs", base / "夜间同段独立复核样本_20261211", "独立评估清单.csv", "独立官方车辆标注.csv"),
            ("batch2_2segs", base / "夜间同段独立复核补充样本_20261211", "独立评估清单.csv", "独立车辆标注.csv"),
        ]
    local_data = HERE / "data"
    if (local_data / "batch1_5segs").is_dir() and (local_data / "batch2_2segs").is_dir():
        return [
            ("batch1_5segs", local_data / "batch1_5segs", "独立评估清单.csv", "独立官方车辆标注.csv"),
            ("batch2_2segs", local_data / "batch2_2segs", "独立评估清单.csv", "独立车辆标注.csv"),
        ]
    ext_base = workspace / "03_开发复现"
    return [
        ("batch1_5segs", ext_base / "夜间同段独立复核样本_20261211", "独立评估清单.csv", "独立官方车辆标注.csv"),
        ("batch2_2segs", ext_base / "夜间同段独立复核补充样本_20261211", "独立评估清单.csv", "独立车辆标注.csv"),
    ]


def load_same_segment_cases(data_root: Path | None, workspace: Path) -> list[dict]:
    batches = _resolve_batch_dirs(data_root, workspace)
    cases = []
    for batch_name, folder, manifest_name, ann_name in batches:
        manifest_path = folder / manifest_name
        ann_path = folder / ann_name
        if not manifest_path.is_file() or not ann_path.is_file():
            raise FileNotFoundError(f"Missing same-segment sample manifest or annotations under {folder}")
        truth_by_img: dict[str, list[dict]] = defaultdict(list)
        for row in read_csv(ann_path):
            truth_by_img[row["image_id"]].append(row)
        for row in read_csv(manifest_path):
            seq = row["序列"]
            img_id = row["图像编号"]
            img_path = folder / row["原图路径"]
            if not img_path.is_file():
                img_path = folder / "frames" / seq / row["文件名"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image file {img_path}")
            annotated = truth_by_img[img_id]
            targets = [
                (item["annotation_id"], item)
                for item in annotated
                if str(item.get("truck_evaluable", "0")).strip() == "1"
            ]
            cases.append({
                "batch": batch_name,
                "sequence": seq,
                "split": row.get("官方划分", ""),
                "scene": row.get("场景", ""),
                "image_id": img_id,
                "status": row["图像状态"],
                "scored_truck": row.get("评分卡车", "").strip(),
                "vehicle_desc": row.get("车型或无车") or row.get("车型", ""),
                "path": img_path,
                "annotated": annotated,
                "targets": targets,
            })
    return cases


def classify_with_prep(prep: RoadPreparation, classifier, source: Path):
    t0 = perf_counter()
    with source.open("rb") as stream:
        pixels, _ = prep.prepare(stream, 12)
    scores = classifier(pixels[None])[0]
    elapsed_ms = (perf_counter() - t0) * 1000.0
    pred_idx = int(scores.argmax())
    return pred_idx, CLASSES[pred_idx], [int(s) for s in scores], elapsed_ms


def run_evaluation(data_root: Path | None, workspace: Path, out_dir: Path) -> dict:
    cases = load_same_segment_cases(data_root, workspace)
    _, classifier = image_reference(VEHICLE_MODEL, True)
    official_prep = RoadPreparation("aerial", use_image_cache=False)
    replay_prep = RoadPreparation("aerial", road_box=(0, 0, 1, 1), road_box_mode="replay", use_image_cache=False)

    frame_rows = []
    truck_rows = []
    replay_rows = []

    for case in cases:
        # 1. Official single-box automatic evaluation
        pred_idx, pred_label, scores, elapsed_ms = classify_with_prep(official_prep, classifier, case["path"])
        selection = official_prep.last_selection
        decision = decide_road(selection, pred_idx)
        chosen = decision["selected_box_pixels"]
        found = bool(decision["located"])
        assignments = assign_unique([{"output_id": "0", "box": chosen}], case["annotated"], box_format="xywh") if found and chosen else []
        owner = assignments[0]["annotation_id"] if assignments else ""
        qualifies = [
            box for box, conf in zip(selection["candidate_pixels"], selection["candidate_confidence"], strict=True)
            if conf >= AERIAL_CONFIDENCE and min(box[2:]) > 0
        ]

        # Track whether chosen box matches ANY annotated car when targets exist
        chosen_is_car_or_truck = decision["status"] in ("car", "truck")
        frame_rows.append({
            "batch": case["batch"],
            "sequence": case["sequence"],
            "split": case["split"],
            "scene": case["scene"],
            "image_id": case["image_id"],
            "filename": case["path"].name,
            "ground_truth_state": case["status"],
            "vehicle_desc": case["vehicle_desc"],
            "located": int(found),
            "report_vehicle": int(decision["report_vehicle"]),
            "road_status": decision["status"],
            "pred_class": pred_label,
            "car_or_truck_pred": int(chosen_is_car_or_truck),
            "matched_annotation": owner,
            "chosen_conf": f"{selection['chosen'][4]:.6f}",
            "chosen_box_xywh": " ".join(f"{v:.2f}" for v in (chosen or ())),
            "host_ms": f"{elapsed_ms:.3f}",
            "scores": " ".join(map(str, scores)),
        })

        for tid, target in case["targets"]:
            best_iou = max((iou_xyxy(box, target, box_format="xywh") for box in qualifies), default=0.0)
            chosen_iou = iou_xyxy(chosen, target, box_format="xywh") if found and chosen else 0.0
            l1_qualified = best_iou >= 0.50
            l2_selected = found and (owner in target["annotation_id"].split(";")) and chosen_iou >= 0.50
            l3_vehicle_act = l2_selected and decision["status"] in ("car", "truck")
            l4_exact_truck = l2_selected and decision["status"] == "truck"
            truck_rows.append({
                "batch": case["batch"],
                "sequence": case["sequence"],
                "image_id": case["image_id"],
                "filename": case["path"].name,
                "track_id": tid,
                "l1_qualified_proposal": int(l1_qualified),
                "l2_single_box_selected": int(l2_selected),
                "l3_car_or_truck": int(l3_vehicle_act),
                "l4_exact_truck": int(l4_exact_truck),
                "best_proposal_iou": f"{best_iou:.6f}",
                "chosen_iou": f"{chosen_iou:.6f}",
                "pred_class": pred_label,
                "road_status": decision["status"],
            })

            # 2. Ground-truth truck-box Replay verification (isolating locator vs classifier loss)
            x1, x2, y1, y2 = float(target["x1"]), float(target["x2"]), float(target["y1"]), float(target["y2"])
            replay_prep.road_box = (x1, y1, x2 - x1, y2 - y1)
            r_idx, r_label, r_scores, r_ms = classify_with_prep(replay_prep, classifier, case["path"])
            r_dec = decide_road(replay_prep.last_selection, r_idx, manual=True)
            replay_rows.append({
                "sequence": case["sequence"],
                "image_id": case["image_id"],
                "track_id": tid,
                "gt_xywh": f"{x1:.2f} {y1:.2f} {x2-x1:.2f} {y2-y1:.2f}",
                "replay_pred": r_label,
                "replay_road_status": r_dec["status"],
                "replay_car_or_truck": int(r_dec["status"] in ("car", "truck")),
                "replay_exact_truck": int(r_dec["status"] == "truck"),
                "car_score": r_scores[1],
                "truck_score": r_scores[9],
            })

    # Per-track summary
    track_keys = sorted({(r["sequence"], r["track_id"]) for r in truck_rows})
    track_rows = []
    for seq, tid in track_keys:
        t_frames = [r for r in truck_rows if (r["sequence"], r["track_id"]) == (seq, tid)]
        r_frames = [r for r in replay_rows if (r["sequence"], r["track_id"]) == (seq, tid)]
        track_rows.append({
            "sequence": seq,
            "track_id": tid,
            "scored_frames": len(t_frames),
            "l1_qualified_frames": sum(r["l1_qualified_proposal"] for r in t_frames),
            "l2_selected_frames": sum(r["l2_single_box_selected"] for r in t_frames),
            "l3_car_or_truck_frames": sum(r["l3_car_or_truck"] for r in t_frames),
            "l4_exact_truck_frames": sum(r["l4_exact_truck"] for r in t_frames),
            "track_hit_l2": int(any(r["l2_single_box_selected"] for r in t_frames)),
            "track_hit_l4_official": int(any(r["l4_exact_truck"] for r in t_frames)),
            "gt_replay_car_or_truck_frames": sum(r["replay_car_or_truck"] for r in r_frames),
            "gt_replay_exact_truck_frames": sum(r["replay_exact_truck"] for r in r_frames),
            "gt_replay_track_hit": int(any(r["replay_exact_truck"] for r in r_frames)),
        })

    # Per-sequence summary
    seq_order = list(dict.fromkeys(r["sequence"] for r in frame_rows))
    seq_summary = []
    for seq in [*seq_order, "TOTAL"]:
        f_sub = [r for r in frame_rows if seq in (r["sequence"], "TOTAL")]
        t_sub = [r for r in truck_rows if seq in (r["sequence"], "TOTAL")]
        tr_sub = [r for r in track_rows if seq in (r["sequence"], "TOTAL")]
        r_sub = [r for r in replay_rows if seq in (r["sequence"], "TOTAL")]
        pos_f = [r for r in f_sub if r["ground_truth_state"] == "有车"]
        neg_f = [r for r in f_sub if r["ground_truth_state"] == "确认无车"]
        seq_summary.append({
            "sequence": seq,
            "frames_total": len(f_sub),
            "positive_truck_frames": len(pos_f),
            "negative_novehicle_frames": len(neg_f),
            "negative_located": sum(r["located"] for r in neg_f),
            "negative_false_positives": sum(r["report_vehicle"] for r in neg_f),
            "positive_located": sum(r["located"] for r in pos_f),
            "positive_report_car_or_truck": sum(r["report_vehicle"] for r in pos_f),
            "positive_report_truck": sum(1 for r in pos_f if r["road_status"] == "truck"),
            "truck_tracks": len(tr_sub),
            "l1_qualified_frames": sum(r["l1_qualified_proposal"] for r in t_sub),
            "l2_selected_frames": sum(r["l2_single_box_selected"] for r in t_sub),
            "l3_car_or_truck_frames": sum(r["l3_car_or_truck"] for r in t_sub),
            "l4_exact_truck_frames": sum(r["l4_exact_truck"] for r in t_sub),
            "l4_tracks_official": sum(r["track_hit_l4_official"] for r in tr_sub),
            "gt_replay_exact_truck_frames": sum(r["replay_exact_truck"] for r in r_sub),
            "gt_replay_tracks": sum(r["gt_replay_track_hit"] for r in tr_sub),
        })

    # Also aggregate any historical development / prior independent summaries if present
    total_row = seq_summary[-1]
    l0 = len(truck_rows)
    l1 = total_row["l1_qualified_frames"]
    l2 = total_row["l2_selected_frames"]
    l3 = total_row["l3_car_or_truck_frames"]
    l4 = total_row["l4_exact_truck_frames"]
    gt_l3 = sum(r["replay_car_or_truck"] for r in replay_rows)
    gt_l4 = sum(r["replay_exact_truck"] for r in replay_rows)

    funnel = {
        "schema": "epv32-same-segment-night-closure-v1",
        "model": str(VEHICLE_MODEL.relative_to(ROOT).as_posix()),
        "model_header_sha256": sha256_file(VEHICLE_MODEL / "cifar_int8.h"),
        "segments_total": len(seq_order),
        "frames_total": len(frame_rows),
        "positive_truck_frames": total_row["positive_truck_frames"],
        "negative_novehicle_frames": total_row["negative_novehicle_frames"],
        "negative_sequences_with_pos_and_neg": sum(
            1 for s in seq_summary[:-1] if s["positive_truck_frames"] > 0 and s["negative_novehicle_frames"] > 0
        ),
        "prior_same_segment_sequences": 1,
        "prior_road_negative_sequence": "N04042",
        "excluded_non_road_negative_sequence": "N04043 (园区步道负图, 2/2误报, 不计入道路负序列)",
        "combined_same_segment_sequences_including_prior": 1 + len(seq_order),
        "negative_false_positives": total_row["negative_false_positives"],
        "negative_false_positive_rate": round(total_row["negative_false_positives"] / max(1, total_row["negative_novehicle_frames"]), 4),
        "truck_tracks": total_row["truck_tracks"],
        "waterfall_frame_level": {
            "L0_annotated_truck_frames": l0,
            "L1_qualified_proposal_iou_ge_0_50": l1,
            "L2_single_box_selected_iou_ge_0_50": l2,
            "L3_vehicle_activated_car_or_truck": l3,
            "L4_exact_truck": l4,
            "loss_L0_to_L1_locator_recall_gap": l0 - l1,
            "loss_L1_to_L2_single_box_selection_gap": l1 - l2,
            "loss_L2_to_L3_classifier_non_vehicle_gap": l2 - l3,
            "loss_L3_to_L4_truck_vs_car_confusion_gap": l3 - l4,
        },
        "gt_box_replay_classifier_ceiling": {
            "frames": l0,
            "replay_car_or_truck": gt_l3,
            "replay_exact_truck": gt_l4,
            "replay_tracks_exact_truck": total_row["gt_replay_tracks"],
            "replay_tracks_total": total_row["truck_tracks"],
        },
        "per_sequence": seq_summary[:-1],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "same_segment_frames.csv", frame_rows)
    write_csv(out_dir / "same_segment_trucks.csv", truck_rows)
    write_csv(out_dir / "same_segment_tracks.csv", track_rows)
    write_csv(out_dir / "same_segment_summary.csv", seq_summary)
    write_csv(out_dir / "same_segment_gt_replay.csv", replay_rows)
    write_json_atomic(str(out_dir / "waterfall_funnel.json"), funnel)

    md_lines = [
        "# 第 18 天同段夜间正负样本独立闭合复核（7 段 33 帧）",
        "",
        f"- **评测规模**：`{len(seq_order)}` 个独立夜间同段序列（每段均同时包含人工确认卡车轨迹与确认无车参考帧），合计 `{len(frame_rows)}` 帧（`{total_row['positive_truck_frames']}` 帧卡车 / `{total_row['truck_tracks']}` 条轨迹 + `{total_row['negative_novehicle_frames']}` 帧确认无车）。连同第 15 天既有纯无车道路负序列 **`N04042`**（3 帧确认无车、误报 `0/3`），已验证独立夜间道路负序列总数达到 **`{1 + len(seq_order)}` 段**（超过设计报告目标 `>= 5` 段；园区步道负图 `N04043` 仍单列，不计入道路负序列）。",
        f"- **模型与策略**：不重训权重（`{VEHICLE_MODEL.relative_to(ROOT).as_posix()}`，`cifar_int8.h` SHA-256 `{funnel['model_header_sha256'][:16]}...`），沿用正式单框 `RoadPreparation(mode=\"aerial\")` + `decide_road` 复核边界，并并行运行官方标注真框 `Replay` 分离定位器损失与 12×12 INT8 分类器损失。",
        f"- **无车负帧门禁**：`{total_row['negative_novehicle_frames']}` 帧人工确认无车画面上，正式单框选框有效 `{total_row['negative_located']}` 帧、误报车辆 **`{total_row['negative_false_positives']}/{total_row['negative_novehicle_frames']}`**（误报率 `{funnel['negative_false_positive_rate']*100:.2f}%`）。",
        "",
        "## 四级损失瀑布（L1 候选召回 → L2 单框选中 → L3 Car∪Truck 激活 → L4 Truck 命中）",
        "",
        "| 层级 | 帧数 | 占标注卡车帧 | 相比上一级损失来源 |",
        "|---|---:|---:|---|",
        f"| `L0` 人工核对卡车标注帧 | {l0} | 100.0% | 基准（9 条独立夜间卡车轨迹） |",
        f"| `L1` YOLOX 合格候选 (`IoU ≥ 0.50`) | {l1} | {100*l1/max(1,l0):.1f}% | 定位器未提出合格候选 (`-{l0-l1}`) |",
        f"| `L2` 正式单框最终选中 (`IoU ≥ 0.50`) | {l2} | {100*l2/max(1,l0):.1f}% | 同图多车/中心权重竞争 (`-{l1-l2}`) |",
        f"| `L3` 12×12 激活 `Car ∪ Truck` | {l3} | {100*l3/max(1,l0):.1f}% | 暗光/远距缩至 12×12 后泛化丢失 (`-{l2-l3}`) |",
        f"| `L4` 精确报出 `Truck` | {l4} | {100*l4/max(1,l0):.1f}% | 汽车 vs 卡车细粒度混淆 (`-{l3-l4}`) |",
        f"| **GT 真框 Replay 上界对照** | **{gt_l4}/{l0}** (`Car∪Truck={gt_l3}`) | **{100*gt_l4/max(1,l0):.1f}%** | 轨迹级真框 Replay `{total_row['gt_replay_tracks']}/{total_row['truck_tracks']}` 条 |",
        "",
        "## 分序列明细",
        "",
        "| 序列 | 划分 | 总帧 | 有车帧 | 无车帧 | 无车误报 | L1候选 | L2选中 | L3报车 | L4报卡车 | 轨迹(正式/Replay) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    split_by_seq = {c["sequence"]: c["split"] for c in cases}
    for s in seq_summary[:-1]:
        md_lines.append(
            f"| `{s['sequence']}` | {split_by_seq.get(s['sequence'], '—')} | {s['frames_total']} | "
            f"{s['positive_truck_frames']} | {s['negative_novehicle_frames']} | {s['negative_false_positives']} | "
            f"{s['l1_qualified_frames']} | {s['l2_selected_frames']} | {s['l3_car_or_truck_frames']} | "
            f"{s['l4_exact_truck_frames']} | {s['l4_tracks_official']}/{s['truck_tracks']} (Replay {s['gt_replay_tracks']}/{s['truck_tracks']}) |"
        )
    md_lines.append(
        f"| **合计 (7 段)** | train+val+test | **{total_row['frames_total']}** | **{total_row['positive_truck_frames']}** | "
        f"**{total_row['negative_novehicle_frames']}** | **{total_row['negative_false_positives']}** | "
        f"**{l1}** | **{l2}** | **{l3}** | **{l4}** | "
        f"**{total_row['l4_tracks_official']}/{total_row['truck_tracks']} (Replay {total_row['gt_replay_tracks']}/{total_row['truck_tracks']})** |"
    )
    (out_dir / "README.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return funnel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Dataset root (defaults to packaged ./data if present, else workspace/03_开发复现)")
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    funnel = run_evaluation(args.data_root, args.workspace.resolve(), args.out.resolve())
    print(json.dumps({
        "segments_total": funnel["segments_total"],
        "combined_same_segment_sequences": funnel["combined_same_segment_sequences_including_prior"],
        "frames_total": funnel["frames_total"],
        "negative_false_positives": f"{funnel['negative_false_positives']}/{funnel['negative_novehicle_frames']}",
        "waterfall_frame_level": funnel["waterfall_frame_level"],
        "gt_box_replay": funnel["gt_box_replay_classifier_ceiling"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
